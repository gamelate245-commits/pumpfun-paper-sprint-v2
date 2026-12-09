// Pump.fun 6H Paper Sprint — paper-trading bot v2 (Node 22, standard library only).
// make.fun program entry for the "Pump.fun 6H Paper Sprint: Free Entry, Top 10 Paid" bounty.
//
// A DIFFERENT strategy family from v6 (the quiet-eligibility scalper). What an
// independent backtest of the dev window (764 eligible coins, own evaluator built
// from the kit's public fee/latency model) showed:
//  - Trade count in the eligibility slot is the strongest short-horizon signal:
//    the more trades a coin had in the slot where it first reached 1 SOL of real
//    reserves, the better the next ~40 seconds look. Mean PnL per trip rises
//    monotonically with the threshold: >=6 trades -0.00077 SOL, >=7 -0.00041,
//    >=8 +0.00024, >=9 +0.00181, >=10 +0.00187, with win rates 0.32 -> 0.54.
//    (Intra-slot pump size, the signal v6 filtered on, does NOT help once trade
//    count is used: adding an intra-pump cap to this filter collapses the edge.)
//  - >=7 trades is the sweet spot: ~31 such coins per 6h window (comfortably above
//    the 20-trip guardrail), while >=8 already averages only ~17 per 6h and would
//    risk failing the guardrail. Bootstrapping 25 random trips from the >=7 pool
//    gives P(net > 0) ~ 0.51, vs ~0.29 for v6's quiet coins — the first variant
//    found that beats v6 on the metric that decides the prize, and it is stable
//    across the window's two halves (0.49 / 0.48 with the exits below).
//  - Exits: take profit +6%, stop loss -8%, trailing exit -8% from the peak since
//    entry, 100-slot (~40s) timeout. Wider stops than v6's (-5%) fit hot coins:
//    they wiggle more before continuing up, and cutting them at -5% throws away
//    the continuation this filter buys.
//  - Same trip discipline as v6: only the first 25 filled buys, then stop — with
//    a near-zero mean per trip, few trips maximise the chance of landing positive
//    on the fresh window (variance helps, drift does not compound).
//  - BUY: a hot coin the moment its size cap allows a >= 0.01 SOL buy (real SOL
//    reserve reached 1 SOL), one 0.05 SOL stake, first eligibility only, price not
//    already > 50% above the eligibility price. A buy rejected for slippage is lost.
//  - SELL: +6% take-profit, -8% stop/trailing, or 100-slot timeout. A sell in
//    flight is tracked so a rejected sell leaves the position sellable again.
//  - Guardrails respected: at most 5 open positions, at most 16 orders per batch,
//    no shorts, no leverage, buys sized to the per-mint cap. Fully deterministic:
//    no clock, no environment, no Math.random — every decision is a pure function
//    of the replay state.
//
// The grader runs it as `node /bot/main.ts` with the repo mounted at /bot.

import { LAMPORTS_PER_SOL, runBot, type BuyInput, type SellInput } from './vendor/makefun-bot.ts';

const STAKE_LAMPORTS = LAMPORTS_PER_SOL / 20n; // 0.05 SOL per buy
const MIN_BUY_LAMPORTS = LAMPORTS_PER_SOL / 100n; // 0.01 SOL: the guardrail's round-trip minimum
const FRESH_SLOTS = 600; // buy only within ~2 minutes of first eligibility
const MAX_RUN_FROM_ELIGIBLE_NUM = 3n; // skip if already > 50% above the eligibility price
const MAX_RUN_FROM_ELIGIBLE_DEN = 2n;
const MIN_TRADES_IN_ELIGIBILITY_SLOT = 7; // hot-coin filter: >= 7 trades in the eligibility slot
const MAX_TRIPS = 25; // stop buying after 25 filled buys (guardrail needs >= 20)
const TAKE_PROFIT_NUM = 53n; // sell at +6% from entry
const TAKE_PROFIT_DEN = 50n;
const STOP_LOSS_NUM = 23n; // sell at -8% from entry
const STOP_LOSS_DEN = 25n;
const TRAILING_NUM = 23n; // sell at -8% from the peak since entry
const TRAILING_DEN = 25n;
const MAX_HOLD_SLOTS = 100; // ~40 seconds, then exit whatever the price does
const BUY_SLIPPAGE_BPS = 1000; // 10%: entries must not chase a vanished price
const SELL_SLIPPAGE_BPS = 10_000; // exits must go through

/** Price of a curve in SOL per token, as a float ratio of its virtual reserves. */
function priceOf(virtualQuote: bigint, virtualToken: bigint): number {
  if (virtualToken === 0n) return 0;
  return Number(virtualQuote) / Number(virtualToken);
}

/** A coin is hot when its eligibility slot carried enough trades. The count
 *  must be a sane non-negative integer; anything else means the batch data is
 *  unusable for this coin, so it is never bought. */
function qualifiesAsHot(tradeCount: number): boolean {
  if (!Number.isFinite(tradeCount) || tradeCount < 0) return false;
  return tradeCount >= MIN_TRADES_IN_ELIGIBILITY_SLOT;
}

/** Why a position should exit now, if it should: take-profit, stop-loss,
 *  trailing stop from the peak since entry, or the hold timeout. */
function exitReason(entry: EntryTrack, price: number, slot: number): string | null {
  const tp = (entry.entryPrice * Number(TAKE_PROFIT_NUM)) / Number(TAKE_PROFIT_DEN);
  const sl = (entry.entryPrice * Number(STOP_LOSS_NUM)) / Number(STOP_LOSS_DEN);
  const trail = (entry.peakPrice * Number(TRAILING_NUM)) / Number(TRAILING_DEN);
  if (price >= tp) return 'take-profit';
  if (price <= sl) return 'stop-loss';
  if (price <= trail) return 'trailing-stop';
  if (slot - entry.entrySlot > MAX_HOLD_SLOTS) return 'timeout';
  return null;
}

interface CoinTrack {
  decided: boolean; // a buy was already sent for this coin
  rejected: boolean; // failed the hot-coin filter: never buy
  eligibleSlot: number; // first slot where the size cap allowed a >= 0.01 SOL buy (-1: not yet)
  eligiblePrice: number; // price at first eligibility (end of that slot)
}

interface EntryTrack {
  entryPrice: number; // executed price from the buy fill (quote / tokens)
  entrySlot: number;
  peakPrice: number; // highest price seen since entry
}

const coins = new Map<string, CoinTrack>();
const entries = new Map<string, EntryTrack>();
const sellPending = new Set<string>();
let buysFilled = 0;
let buysInFlight = 0;

await runBot({
  onBatch(state, batch) {
    const { caps } = state.hello;
    const tx = state.txFeeLamports();

    // Fold this batch's fills into the entry book: a filled buy sets the entry price
    // and counts toward the trip cap; any resolution of a sell clears its in-flight
    // mark (a rejected sell stays sellable). A resolved buy clears its in-flight mark.
    for (const fill of batch.fills) {
      if (fill.side === 'buy') {
        buysInFlight -= 1;
        if (fill.status === 'filled') {
          buysFilled += 1;
          const tokens = BigInt(fill.token_amount);
          const quote = BigInt(fill.quote_lamports);
          if (tokens > 0n) {
            entries.set(fill.mint, {
              entryPrice: Number(quote) / Number(tokens),
              entrySlot: fill.slot,
              peakPrice: Number(quote) / Number(tokens),
            });
          }
        }
      }
      if (fill.side === 'sell') {
        sellPending.delete(fill.mint);
        if (fill.status === 'filled') entries.delete(fill.mint);
      }
    }

    // Register new coins from this batch's events; drop completed ones.
    for (const e of batch.events) {
      if (e.event === 'CreateEvent') {
        if (!coins.has(e.mint)) {
          coins.set(e.mint, { decided: false, rejected: false, eligibleSlot: -1, eligiblePrice: 0 });
        }
      } else if (e.event === 'CompleteEvent') {
        coins.delete(e.mint);
      }
    }

    // Per-mint trade count in THIS batch (this slot), for the hot-coin filter: a
    // coin is judged on the slot where it first becomes eligible, and that slot's
    // trades are exactly this batch's events for the mint.
    const tradeCount = new Map<string, number>();
    for (const e of batch.events) {
      if (e.event !== 'TradeEvent') continue;
      tradeCount.set(e.mint, (tradeCount.get(e.mint) ?? 0) + 1);
    }

    // A coin becomes eligible the first batch its size cap allows a >= 0.01 SOL buy.
    // Only hot ones qualify: at least 7 trades in the eligibility slot. A cold one
    // is rejected for good (its eligibility slot is past).
    for (const [mint, track] of coins) {
      if (track.decided || track.rejected || track.eligibleSlot >= 0) continue;
      const curve = state.curves.get(mint);
      if (curve === undefined || curve.complete) continue;
      if (state.maxBuyLamports(mint) >= MIN_BUY_LAMPORTS) {
        const endPrice = priceOf(curve.virtual_quote_reserves, curve.virtual_token_reserves);
        const n = tradeCount.get(mint) ?? 0;
        if (!qualifiesAsHot(n)) {
          track.rejected = true;
          continue;
        }
        track.eligibleSlot = batch.slot;
        track.eligiblePrice = endPrice;
      }
    }

    const orders: Array<BuyInput | SellInput> = [];

    // 1) Exits first: free position slots before deciding new buys.
    for (const [mint, holding] of state.positions) {
      if (sellPending.has(mint)) continue;
      const curve = state.curves.get(mint);
      const entry = entries.get(mint);
      if (curve === undefined || curve.complete || entry === undefined) continue;
      const price = priceOf(curve.virtual_quote_reserves, curve.virtual_token_reserves);
      if (!Number.isFinite(price) || price <= 0) continue;
      if (price > entry.peakPrice) entry.peakPrice = price;
      if (exitReason(entry, price, batch.slot) !== null) {
        orders.push({
          side: 'sell',
          mint,
          token_amount: holding.token_amount,
          max_slippage_bps: SELL_SLIPPAGE_BPS,
        });
        sellPending.add(mint);
      }
    }

    // 2) Entries: reconsider EVERY undecided hot coin each batch, fresh ones first
    // by eligibility slot, while slots, cash and the trip cap allow.
    let free = state.freeCashLamports();
    let slots = caps.max_open_positions - state.committedPositionCount();
    const fresh: Array<[string, CoinTrack]> = [];
    for (const [mint, track] of coins) {
      if (track.decided || track.rejected || track.eligibleSlot < 0) continue;
      if (batch.slot - track.eligibleSlot > FRESH_SLOTS) continue;
      fresh.push([mint, track]);
    }
    fresh.sort((a, b) => a[1].eligibleSlot - b[1].eligibleSlot);
    for (const [mint, track] of fresh) {
      if (orders.length >= caps.max_orders_per_batch || slots <= 0) break;
      if (buysFilled + buysInFlight >= MAX_TRIPS) break;
      const curve = state.curves.get(mint);
      if (curve === undefined || curve.complete) {
        coins.delete(mint);
        continue;
      }
      const price = priceOf(curve.virtual_quote_reserves, curve.virtual_token_reserves);
      if (!Number.isFinite(price) || price <= 0 || track.eligiblePrice <= 0) continue;
      const tooHigh = (track.eligiblePrice * Number(MAX_RUN_FROM_ELIGIBLE_NUM)) / Number(MAX_RUN_FROM_ELIGIBLE_DEN);
      if (price > tooHigh) continue;
      const cap = state.maxBuyLamports(mint);
      if (cap < MIN_BUY_LAMPORTS) continue;
      const amount = cap < STAKE_LAMPORTS ? cap : STAKE_LAMPORTS;
      if (free < amount + tx) continue;
      track.decided = true;
      buysInFlight += 1;
      orders.push({ side: 'buy', mint, quote_lamports: amount, max_slippage_bps: BUY_SLIPPAGE_BPS });
      free -= amount + tx;
      slots -= 1;
    }

    return orders;
  },
});
