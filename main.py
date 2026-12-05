# coding=utf-8
"""
价值蓝筹低波策略 —— EP分位 + GLMSDI 市场状态 + 分批止盈版
============================================================
核心优化：
  1. EP 截面分位替代静态股息率硬门槛（提升买入端胜率）
  2. GLMSDI 市场宽度 + 5日动量确认替代 MA200（改善状态判断滞后）
  3. 熊市保留 MA20 过滤（放宽容差），不再关闭趋势保护
  4. 熊市不再截断持仓数量，改降总暴露至 30%
  5. 删除三层利润锁定，降低止盈端过拟合
"""

from __future__ import absolute_import

import datetime
import os
import json
import numpy as np
import pandas as pd

from gm.api import *


# ==========================================
# 模块 1：初始化与调度
# ==========================================
def init(context):
    # ---- 策略基础参数 ----
    context.pool_index = 'SHSE.000300'#000300/16上证50
    context.lookback = 120
    context.holding_num = 4
    context.cash_buffer = 0.12
    context.roe_min = 8.0
    context.industry_max = 2
    context.is_bear_market = True
    context.last_algo_day = None
    context.last_risk_day = None

    # ---- 因子权重（EP 纳入打分，dy 退出打分只做底线）----
    context.w_vol = 0.20
    context.w_mdd = 0.20
    context.w_roe = 0.20
    context.w_ep = 0.25
    context.w_trend = 0.15

    # ---- 季线趋势参数 ----
    context.enable_quarter_trend = True
    context.trend_quarters = 8
    context.trend_min_slope = 0.10

    # ---- 基础风控参数 ----
    context.stop_loss_hard = 0.12
    context.atr_stop_mult = 4.0
    context.nav_stop = 0.0
    context.trail_trigger = 0.05

    # ---- 动态止盈核心参数 ----
    context.trail_atr = 3.0
    context.strong_trail_atr = 4.5
    context.trail_floor = 0.02

    context.trail_pct_level1 = 0.10
    context.trail_pct_level2 = 0.08
    context.trail_pct_level3 = 0.06
    context.strong_trail_extra = 0.02

    # 阶梯利润锁定已删除：trigger_line 仅由动态回撤 + ATR + 保本地板决定

    # ---- 分批止盈参数 ----
    context.enable_partial_trail = True
    context.trail_stage1_pnl = 0.25
    context.trail_stage1_ratio = 0.4
    context.trail_stage2_pnl = 0.40
    context.trail_stage2_ratio = 0.3
    context.trail_cool_days = 5

    # ---- 估值过滤参数（EP 分位替代静态股息率门槛）----
    context.ep_min_percentile = 0.50
    context.dy_floor_bear = 1.5
    context.dy_floor_bull = 1.0
    context.min_candidate_count = 4
    context.enable_ma20_filter_auto = True   # 保留字段，但熊市不再关闭 MA20
    context.ma20_tolerance = 0.98

    # ---- 状态变量 ----
    context.last_rebalance_month = None
    context.pending_buy = []
    context.pending_ready = False
    context.stop_sent = set()
    context.cool_down_dict = {}
    context.atr_dict = {}
    context.highest_price_dict = {}
    context.trail_stage_dict = {}
    context.subscribed = set()
    context.bt_start = context.now
    context.trend_dict = {}
    context.is_bottom_rebound = False
    context.rebound_added = False

    # ========== 第一步：加载本地持久化状态 ==========
    load_state(context)

    # ========== 第二步：启动校准 - GLMSDI 刷新市场状态 ==========
    try:
        today = _today_str(context)
        last_day = get_previous_n_trading_dates(exchange='SHSE', date=today, n=1)[0]
        refresh_market_state(context, last_day)
    except Exception as e:
        print(f"【启动校准】市场状态刷新失败，保持原有状态: {e}")

    # ---------- 第三步：启动校准 - 重建持仓跟踪数据 ----------
    try:
        positions = valid_positions()
        for pos in positions:
            sym = pos['symbol']
            cost = float(pos.get('vwap', 0))
            current_price = get_price(sym, _today_str(context)) or cost

            atr = get_atr_20(sym, _today_str(context))
            if atr:
                context.atr_dict[sym] = atr

            if sym not in context.highest_price_dict:
                context.highest_price_dict[sym] = current_price

            qt = quarter_trend(
                sym, _today_str(context),
                n_quarters=context.trend_quarters,
                min_slope=context.trend_min_slope
            )
            context.trend_dict[sym] = qt.get('up_close', False) if qt else False

        print(f"【启动校准】已同步 {len(positions)} 只持仓的风控跟踪数据")
    except Exception as e:
        print(f"【启动校准】持仓数据重建失败: {e}")

    # ========== 定时调度任务 ==========
    schedule(schedule_func=algo,            date_rule='1d', time_rule='09:35:00')
    schedule(schedule_func=rebalance_buy,   date_rule='1d', time_rule='09:36:00')
    schedule(schedule_func=check_risk,      date_rule='1d', time_rule='14:50:00')

    print(f"蓝筹策略启动，时间={context.now}")
    data_selfcheck(context)


def data_selfcheck(context):
    """启动时检查关键数据接口是否可用"""
    probe = 'SHSE.600519'
    try:
        print("自检 财务主要指标:", stk_get_finance_prime_pt(
            symbols=[probe], fields='roe_weight_avg,rpt_type', date=None, df=False))
    except Exception as e:
        print(f"!! 自检失败 stk_get_finance_prime_pt: {e}")
    try:
        print("自检 估值指标:", stk_get_daily_valuation_pt(
            symbols=[probe], fields='dy_ttm', trade_date=None, df=False))
    except Exception as e:
        print(f"!! 自检失败 stk_get_daily_valuation_pt: {e}")
    try:
        # [FIX] 补测 pe_ttm，EP 因子依赖此字段
        print("自检 PE_TTM:", stk_get_daily_valuation_pt(
            symbols=[probe], fields='pe_ttm', trade_date=None, df=False))
    except Exception as e:
        print(f"!! 自检失败 stk_get_daily_valuation_pt(pe_ttm): {e}")


# ==========================================
# 模块 2：通用工具函数
# ==========================================
def _today_str(context):
    return context.now.strftime('%Y-%m-%d')


def get_price(symbol, end_date):
    """获取最新价格，优先实时行情，兜底日线收盘价"""
    try:
        ticks = current(symbols=symbol)
        if ticks and len(ticks) > 0:
            price = float(ticks[0].get('price') or 0)
            if price > 0:
                return price
    except Exception:
        pass

    try:
        bars = history_n(symbol=symbol, frequency='1d', count=1,
                         fields='close', adjust=ADJUST_NONE,
                         end_time=end_date, df=False)
        if bars:
            return float(bars[-1]['close'])
    except Exception:
        pass
    return None


def close_position(symbol):
    """全平仓"""
    order_target_percent(symbol=symbol, percent=0,
                         order_type=OrderType_Market,
                         position_side=PositionSide_Long)


def close_position_partial(symbol, ratio):
    """部分平仓，卖出指定比例仓位，自动处理A股整手（100股整数倍）"""
    all_pos = get_position() or []
    pos = None
    for p in all_pos:
        if p.get('symbol') == symbol and p.get('position_side') == PositionSide_Long:
            pos = p
            break

    if not pos or pos.get('volume', 0) <= 0:
        return 0.0

    total_volume = int(pos['volume'])
    sell_volume = int(total_volume * ratio)
    sell_volume = max(0, sell_volume // 100 * 100)
    if sell_volume < 100:
        sell_volume = total_volume
    if sell_volume <= 0:
        return 0.0

    remain_volume = total_volume - sell_volume
    order_target_volume(symbol=symbol, volume=remain_volume,
                        order_type=OrderType_Market,
                        position_side=PositionSide_Long)

    price = float(pos.get('vwap', 0))
    return sell_volume * price


def get_future_trading_date(start_date_str, n):
    """获取从起始日期开始第n个交易日的日期字符串"""
    try:
        start_dt = datetime.datetime.strptime(start_date_str, '%Y-%m-%d')
        end_dt = start_dt + datetime.timedelta(days=60)
        dates = get_trading_dates(exchange='SHSE',
                                  start_date=start_date_str,
                                  end_date=end_dt.strftime('%Y-%m-%d'))
        if dates and len(dates) > n:
            return str(dates[n])[:10]
    except Exception:
        pass
    return (datetime.datetime.strptime(start_date_str, '%Y-%m-%d')
            + datetime.timedelta(days=30)).strftime('%Y-%m-%d')


def get_atr_20(symbol, end_date):
    """过去20日ATR，不复权价计算，与持仓成本同口径"""
    try:
        bars = history_n(symbol=symbol, frequency='1d', count=21,
                         fields='high,low,close', adjust=ADJUST_NONE,
                         end_time=end_date, df=True)
        if bars is None or len(bars) < 21:
            return None
        trs = []
        highs = bars['high'].astype(float).values
        lows = bars['low'].astype(float).values
        closes = bars['close'].astype(float).values
        for i in range(1, 21):
            h, l, pc = highs[i], lows[i], closes[i - 1]
            trs.append(max(h - l, abs(h - pc), abs(l - pc)))
        return float(sum(trs) / 20.0)
    except Exception:
        return None


# ==========================================
# [NEW] GLMSDI 市场宽度 + 状态刷新
# ==========================================
def calc_glmsdi(symbols, end_date, window=30):
    """GLMSDI：收盘价高于自身30日均线的成分股比例（市场宽度）"""
    above = 0
    total = 0
    for sym in symbols:
        try:
            bars = history_n(symbol=sym, frequency='1d', count=window,
                             fields='close', adjust=ADJUST_PREV,
                             end_time=end_date, df=False)
            if not bars or len(bars) < window:
                continue
            closes = [float(b['close']) for b in bars]
            ma = sum(closes) / window
            if closes[-1] > ma:
                above += 1
            total += 1
        except Exception:
            continue
    return above / total if total > 0 else 0.5


def refresh_market_state(context, last_day):
    """GLMSDI 市场宽度 + 5日动量确认，刷新 context.is_bear_market"""
    try:
        cons = stk_get_index_constituents(index=context.pool_index, trade_date=last_day)
        symbols = list(cons['symbol']) if cons is not None and len(cons) > 0 else []
    except Exception as e:
        print(f"[市场状态] 成分股获取失败，保持原状态: {e}")
        return

    if not symbols:
        print("[市场状态] 成分股为空，保持原状态")
        return

    glmsdi = calc_glmsdi(symbols, last_day)
    is_bear = glmsdi < 0.35
    # 宽度未极端恶化 + 5日动量转正 → 解除防御
    if is_bear and glmsdi > 0.25:
        try:
            idx_bars = history_n(symbol=context.pool_index, frequency='1d', count=6,
                                 fields='close', end_time=last_day, df=False)
            if idx_bars and len(idx_bars) >= 6:
                mom5 = float(idx_bars[-1]['close']) / float(idx_bars[0]['close']) - 1
                if mom5 > 0.02:
                    is_bear = False
        except Exception:
            pass
    context.is_bear_market = is_bear
    print(f"[市场状态] GLMSDI={glmsdi:.2f} → {'熊市防御' if is_bear else '正常仓位'}")


def valid_positions():
    """过滤无效幽灵仓位"""
    out = []
    for p in get_position() or []:
        if p.get('volume', 0) > 0 and float(p.get('vwap') or 0) > 0:
            out.append(p)
    return out


def ensure_subscribed(context, symbols):
    """实盘/仿真模式订阅实时行情"""
    try:
        if getattr(context, 'mode', None) != MODE_LIVE:
            return
        for s in symbols:
            if s in context.subscribed:
                continue
            subscribe(symbols=s, frequency='tick')
            context.subscribed.add(s)
    except Exception as e:
        print(f"订阅失败 {symbols}: {e}")


# ==========================================
# 状态持久化
# ==========================================
STATE_FILE = "strategy_state.json"


def save_state(context):
    state = {
        "pending_buy": context.pending_buy,
        "pending_ready": context.pending_ready,
        "cool_down_dict": context.cool_down_dict,
        "last_rebalance_month": context.last_rebalance_month,
        "is_bear_market": context.is_bear_market,
        "trail_stage_dict": context.trail_stage_dict,
        "highest_price_dict": context.highest_price_dict,
    }
    try:
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"[状态保存] 失败: {e}")


def load_state(context):
    try:
        if not os.path.exists(STATE_FILE):
            return
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            state = json.load(f)

        if "pending_buy" in state:
            context.pending_buy = state["pending_buy"]
        if "pending_ready" in state:
            context.pending_ready = state["pending_ready"]
        if "cool_down_dict" in state:
            context.cool_down_dict = state["cool_down_dict"]
        if "last_rebalance_month" in state:
            context.last_rebalance_month = state["last_rebalance_month"]
        if "is_bear_market" in state:
            context.is_bear_market = state["is_bear_market"]
        if "trail_stage_dict" in state:
            context.trail_stage_dict = state["trail_stage_dict"]
        if "highest_price_dict" in state:
            context.highest_price_dict = state["highest_price_dict"]

        print("[启动恢复] 已从本地加载历史状态")
    except Exception as e:
        print(f"[启动恢复] 状态文件读取失败，使用默认初始值: {e}")


# ==========================================
# 模块 3：Point-in-Time 基本面获取
# ==========================================
def get_fundamentals_pt(symbols, date_str):
    if not symbols:
        return {}
    try:
        rows = stk_get_finance_prime_pt(
            symbols=symbols, fields='roe_weight_avg,rpt_type', date=date_str, df=False
        )
    except Exception as e:
        print(f"财务数据获取失败: {e}")
        return {}

    out = {}
    for r in (rows or []):
        sym = r.get('symbol')
        if sym:
            out[sym] = r
    return out


def get_dividend_yield_pt(symbols, date_str):
    """获取TTM股息率"""
    if not symbols:
        return {}
    try:
        rows = stk_get_daily_valuation_pt(
            symbols=symbols, fields='dy_ttm', trade_date=date_str, df=False
        )
    except Exception as e:
        print(f"股息率获取失败: {e}")
        return {}

    out = {}
    for r in (rows or []):
        sym = r.get('symbol')
        if sym:
            v = r.get('dy_ttm')
            try:
                if v is not None and v != '':
                    out[sym] = float(v)
            except (TypeError, ValueError):
                pass
    return out


# ==========================================
# [NEW] EP（盈利收益率）获取
# ==========================================
def get_ep_map(symbols, date_str):
    """获取 EP（盈利收益率 = 1/PE_TTM），PE≤0 的亏损股剔除"""
    if not symbols:
        return {}
    try:
        rows = stk_get_daily_valuation_pt(
            symbols=symbols, fields='pe_ttm', trade_date=date_str, df=False
        )
    except Exception as e:
        print(f"EP数据获取失败: {e}")
        return {}
    out = {}
    for r in (rows or []):
        sym = r.get('symbol')
        pe = r.get('pe_ttm')
        try:
            pe = float(pe)
            if pe > 0:
                out[sym] = 1.0 / pe
        except (TypeError, ValueError):
            pass
    return out


# ==========================================
# 模块 4：价格类因子 + 季线趋势
# ==========================================
def calc_vol_mdd(symbol, end_date, lookback):
    try:
        h = history_n(symbol=symbol, frequency='1d', count=lookback + 1,
                      fields='close', adjust=ADJUST_PREV,
                      end_time=end_date, df=True)
    except Exception:
        return None, None
    if h is None or len(h) < max(60, lookback // 2):
        return None, None

    closes = h['close'].astype(float).values
    if np.any(closes <= 0):
        return None, None

    log_ret = np.diff(np.log(closes))
    vol = float(np.std(log_ret, ddof=1) * np.sqrt(252))

    cummax = np.maximum.accumulate(closes)
    mdd = float(np.min(closes / cummax - 1.0))
    return vol, mdd


def _parse_date(s):
    try:
        return datetime.datetime.strptime(str(s)[:10], '%Y-%m-%d')
    except Exception:
        return datetime.datetime.now()


def quarter_trend(symbol, end_date, n_quarters=8, min_slope=0.10):
    """月线合成季线趋势打分"""
    try:
        bars = history_n(symbol=symbol, frequency='1M',
                         count=n_quarters * 3 + 6,
                         fields='close,low,eob',
                         adjust=ADJUST_PREV,
                         end_time=end_date, df=False)
    except Exception:
        return None
    if not bars or len(bars) < n_quarters * 3:
        return None

    qmap = {}
    for b in bars:
        dt = b.get('eob')
        if dt is None:
            continue
        key = (dt.year, (dt.month - 1) // 3 + 1)
        c = float(b['close'])
        l = float(b['low'])
        if key not in qmap:
            qmap[key] = {'close': c, 'low': l}
        else:
            qmap[key]['close'] = c
            qmap[key]['low'] = min(qmap[key]['low'], l)

    end_dt = _parse_date(end_date)
    cur_key = (end_dt.year, (end_dt.month - 1) // 3 + 1)
    keys = sorted(k for k in qmap if k < cur_key)
    if len(keys) < n_quarters:
        return None
    keys = keys[-n_quarters:]

    closes = [qmap[k]['close'] for k in keys]
    lows = [qmap[k]['low'] for k in keys]

    up_close = all(closes[i] > closes[i - 1] for i in range(1, len(closes)))
    up_low = all(lows[i] > lows[i - 1] for i in range(1, len(lows)))
    slope = (closes[-1] / closes[0] - 1.0) if closes[0] > 0 else 0.0

    score = 0.0
    if up_close:
        score += 0.4
    if up_low:
        score += 0.3
    if min_slope > 0:
        score += 0.3 * max(0.0, min(1.0, slope / (min_slope * 5)))

    return {'up_close': up_close, 'up_low': up_low,
            'slope': float(slope), 'score': float(score)}


# ==========================================
# 模块 5：打分与选股
# ==========================================
def percentile_score(values, reverse=False):
    valid = [(s, v) for s, v in values if v is not None and not pd.isna(v)]
    if not valid:
        return {}
    vals = np.array([v for _, v in valid], dtype=float)
    n = len(vals)
    if n == 1:
        return {valid[0][0]: 1.0}

    ranks = pd.Series(vals).rank(method='average', ascending=not reverse)
    scores = (ranks - 1) / (n - 1)
    return {valid[i][0]: float(scores.iloc[i]) for i in range(n)}

import csv

_INDUSTRY_CACHE = None

def get_sw1_industry(symbol):
    """从本地 CSV 读取申万一级行业，免费版替代方案"""
    global _INDUSTRY_CACHE
    if _INDUSTRY_CACHE is None:
        _INDUSTRY_CACHE = {}
        try:
            with open("industry_sw1.csv", "r", encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    _INDUSTRY_CACHE[row["symbol"]] = row["industry"]
            print(f"[行业映射] 已加载 {len(_INDUSTRY_CACHE)} 条本地行业数据")
        except FileNotFoundError:
            print("[行业映射] industry_sw1.csv 不存在，行业上限将退化为无限制")
    return _INDUSTRY_CACHE.get(symbol, "未知")

def select_stocks(context, last_day):
    try:
        cons = stk_get_index_constituents(index=context.pool_index,
                                          trade_date=last_day)
    except Exception as e:
        print(f"成分股获取失败: {e}")
        return []
    if cons is None or len(cons) == 0:
        return []
    symbols = list(cons['symbol'])

    try:
        infos = get_symbols(sec_type1=1010, symbols=symbols,
                            trade_date=last_day,
                            skip_suspended=True, skip_st=True)
    except Exception as e:
        print(f"标的信息获取失败: {e}")
        return []

    # ========== 第一层：合规性基础过滤 ==========
    pool = [
        x['symbol'] for x in (infos or [])
        if x.get('board') == 10100101
        and x.get('listed_date') and x['listed_date'] < context.now
        and x.get('delisted_date') and x['delisted_date'] > context.now
    ]
    if not pool:
        return []

    # ========== 第二层：MA20 趋势过滤（熊市也保留，仅放宽容差）==========
    tol = getattr(context, 'ma20_tolerance', 0.98)
    trend_filter_pool = []
    for sym in pool:
        try:
            trend_bar = history_n(symbol=sym, frequency='1d', count=20,
                                  fields='close', adjust=ADJUST_PREV,
                                  end_time=last_day, df=False)
        except Exception:
            continue
        if not trend_bar or len(trend_bar) < 20:
            continue

        current_price = float(trend_bar[-1]['close'])
        ma20 = sum(float(x['close']) for x in trend_bar) / 20.0
        if current_price >= ma20 * tol:
            trend_filter_pool.append(sym)

    if not trend_filter_pool:
        return []

    # 预计算价格类因子
    vol_raw, mdd_raw = [], []
    for sym in trend_filter_pool:
        v, d = calc_vol_mdd(sym, last_day, context.lookback)
        if v is None:
            continue
        vol_raw.append((sym, v))
        mdd_raw.append((sym, d))

    if not vol_raw:
        return []
    price_pool = [s for s, _ in vol_raw]

    # 获取基本面数据（dy_map 只获取一次）
    fund = get_fundamentals_pt(price_pool, last_day)
    dy_map = get_dividend_yield_pt(price_pool, last_day)
    ep_map = get_ep_map(price_pool, last_day)

    # ========== 第三层：ROE 硬门槛 + 年化处理 ==========
    roe_qualified = []
    roe_raw = []
    for sym in price_pool:
        f = fund.get(sym, {})
        roe = f.get('roe_weight_avg')
        try:
            if roe is None or roe == '':
                continue
            roe = float(roe)
        except (TypeError, ValueError):
            continue

        rpt_type = f.get('rpt_type', 4)
        if rpt_type == 3:
            roe = roe * 4
        elif rpt_type == 5:
            roe = roe * 2
        elif rpt_type == 9:
            roe = roe * 4 / 3

        if roe >= context.roe_min:
            roe_qualified.append(sym)
            roe_raw.append((sym, roe))

    if not roe_qualified:
        print("ROE 筛选后无候选（检查财务接口是否有权限/是否返回 0）")
        return []

    # ========== 第三层补：EP 分位 + 股息率底线 ==========
    dy_floor = context.dy_floor_bear if getattr(context, 'is_bear_market', True) else context.dy_floor_bull
    ep_candidates = []
    for sym in roe_qualified:
        ep = ep_map.get(sym)
        if ep is None:
            continue
        dy = dy_map.get(sym)
        if dy is not None and dy < dy_floor:
            continue
        ep_candidates.append((sym, ep))

    if len(ep_candidates) < context.min_candidate_count:
        print(f"EP+股息底线后不足 {context.min_candidate_count} 只（仅{len(ep_candidates)}只），跳过本月")
        return []

    # EP 截面分位：EP 越高（越便宜）得分越高
    ep_vals = sorted(v for _, v in ep_candidates)
    n_ep = len(ep_vals)
    ep_scores = {}
    for sym, ep in ep_candidates:
        if n_ep <= 1:
            ep_scores[sym] = 1.0
        else:
            ep_scores[sym] = sum(1 for v in ep_vals if v < ep) / (n_ep - 1)

    final_qualified = [s for s, _ in ep_candidates
                       if ep_scores[s] >= context.ep_min_percentile]
    if len(final_qualified) < context.min_candidate_count:
        final_qualified = [s for s, _ in ep_candidates]

    # ========== 第四层：多因子打分排序 ==========
    vol_score = percentile_score([(s, v) for s, v in vol_raw if s in final_qualified],
                                 reverse=True)
    mdd_score = percentile_score([(s, v) for s, v in mdd_raw if s in final_qualified],
                                 reverse=False)
    roe_score = percentile_score([(s, v) for s, v in roe_raw if s in final_qualified],
                                 reverse=False)

    scores = {'vol': vol_score, 'mdd': mdd_score, 'roe': roe_score}
    weights = {'vol': context.w_vol, 'mdd': context.w_mdd, 'roe': context.w_roe}

    # EP 因子直接使用第三层补算好的截面分位得分
    scores['ep'] = {s: ep_scores.get(s, 0.0) for s in final_qualified}
    weights['ep'] = context.w_ep

    # 季线趋势因子
    if context.enable_quarter_trend and context.w_trend > 0:
        trend_scores = {}
        for sym in final_qualified:
            qt = quarter_trend(sym, last_day,
                               n_quarters=context.trend_quarters,
                               min_slope=context.trend_min_slope)
            if qt is not None:
                context.trend_dict[sym] = qt.get('up_close', False)
                trend_scores[sym] = qt['score']
            else:
                context.trend_dict[sym] = False
        if trend_scores:
            scores['trend'] = trend_scores
            weights['trend'] = context.w_trend

    total_w = sum(weights.values())
    if total_w <= 0:
        return []

    total_scores = {}
    for sym in final_qualified:
        total_scores[sym] = sum(
            weights[k] * scores[k].get(sym, 0.0) for k in weights
        ) / total_w

    ranked = sorted(total_scores.items(), key=lambda x: x[1], reverse=True)
    return apply_industry_cap(context, ranked, last_day)


# ==========================================
# 模块 6：行业上限
# ==========================================
def apply_industry_cap(context, ranked, last_day):
    """行业集中度限制：同申万一级行业最多持有 context.industry_max 只"""
    selected = []
    industry_count = {}
    for sym, score in ranked:
        ind = get_sw1_industry(sym)
        if ind != '未知' and industry_count.get(ind, 0) >= context.industry_max:
            continue
        selected.append(sym)
        industry_count[ind] = industry_count.get(ind, 0) + 1
        if len(selected) >= context.holding_num:
            break
    return selected


# ==========================================
# 模块 7：交易执行（卖买分离）
# ==========================================
def rebalance_sell(context, last_day):
    to_buy = select_stocks(context, last_day)
    if not to_buy:
        print(f"{context.now:%Y-%m-%d} 未选出标的，本月跳过调仓")
        context.pending_buy = None
        context.pending_ready = False
        return

    today_str = _today_str(context)
    filtered = []
    for s in to_buy:
        release_date = context.cool_down_dict.get(s)
        if release_date and release_date > today_str:
            continue
        filtered.append(s)

    if not filtered:
        print(f"{context.now:%Y-%m-%d} 候选全部在冷却期内，跳过调仓")
        context.pending_buy = None
        context.pending_ready = False
        return

    # 熊市不再截断持仓数量，改在 rebalance_buy 中降低总暴露

    context.pending_buy = filtered
    context.pending_ready = False

    for p in valid_positions():
        if p['symbol'] not in filtered:
            close_position(p['symbol'])
            print(f"{context.now:%Y-%m-%d %H:%M} 卖出调出: {p['symbol']}")

#买入
def rebalance_buy(context):
    to_buy = getattr(context, 'pending_buy', None)
    if not to_buy:
        return

    if not getattr(context, 'pending_ready', False):
        context.pending_ready = True
        print(f"{context.now:%Y-%m-%d %H:%M} 卖出已提交，买入顺延到下一交易日")
        return

    context.pending_buy = None
    context.pending_ready = False

    held = {p['symbol'] for p in valid_positions()}
    cash = context.account().cash
    nav = float(cash.get('nav', 0) or 0)   # 当前账户总资产（现金 + 股票市值）
    available = float(cash.get('available', 0) or 0)

    # 动态仓位控制：熊市降总暴露，但不截断持仓数量
    is_bear = getattr(context, 'is_bear_market', True)
    if is_bear:
        target_exposure = nav * 0.30
        dynamic_holding_num = min(len(to_buy), context.holding_num)
    else:
        target_exposure = nav * (1.0 - context.cash_buffer)# 目标总仓位，牛市是总资产的88%
        dynamic_holding_num = min(len(to_buy), context.holding_num)
    if dynamic_holding_num == 0:
        return

    hold_value = max(0.0, nav - available)
    budget = min(max(0.0, target_exposure - hold_value), available)
    per_symbol = target_exposure / dynamic_holding_num   # 平分给每只股票的目标金额

    remain = budget
    for sym in to_buy:
        if sym in held:
            continue
        target = min(per_symbol, remain)
        if target <= 0:
            break

        atr = get_atr_20(sym, _today_str(context))
        price_now = get_price(sym, _today_str(context))

        spent = open_position_by_lots(context, sym, target)
        if spent <= 0:
            continue

        qt = quarter_trend(sym, _today_str(context),
                           n_quarters=context.trend_quarters,
                           min_slope=context.trend_min_slope)
        context.trend_dict[sym] = qt['up_close'] if qt else False
        context.trail_stage_dict[sym] = 0
        remain -= spent
        context.stop_sent.discard(sym)
        if atr:
            context.atr_dict[sym] = atr
        if price_now:
            context.highest_price_dict[sym] = price_now
        ensure_subscribed(context, [sym])

        print(f"{context.now:%Y-%m-%d %H:%M} 买入: {sym}, "
              f"目标金额≈{target:.0f}, 实际≈{spent:.0f}")


def open_position_by_lots(context, symbol, target_cash):
    """按目标金额整手买入，返回实际占用资金"""
    price = get_price(symbol, _today_str(context))
    if not price or price <= 0:
        return 0.0

    lots = int(target_cash // (price * 100))
    if lots < 1:
        return 0.0

    volume = lots * 100
    order_target_volume(symbol=symbol, volume=volume,
                        order_type=OrderType_Market,
                        position_side=PositionSide_Long)
    return volume * price


# ==========================================
# 模块 8：日线风控（动态回撤 + 分批止盈）
# ==========================================
def check_risk(context):
    """每天 14:50 执行风控检查"""
    positions = valid_positions()
    if not positions:
        return

    total_nav = float(context.account().cash.get('nav', 0) or 0)
    today_str = _today_str(context)
    held = {p['symbol'] for p in positions}

    for s in list(context.stop_sent):
        if s not in held:
            context.stop_sent.discard(s)
    for s in list(context.trail_stage_dict):
        if s not in held:
            del context.trail_stage_dict[s]

    for pos in positions:
        sym = pos['symbol']

        if sym in context.stop_sent:
            continue

        if int(pos.get('available', 0) or 0) <= 0:
            continue

        cost = float(pos.get('vwap') or 0)
        volume = int(pos.get('volume') or 0)
        if cost <= 0 or volume <= 0:
            continue

        price = get_price(sym, today_str)
        if not price:
            continue

        pnl_ratio = (price - cost) / cost

        highest = max(context.highest_price_dict.get(sym, price), price)
        context.highest_price_dict[sym] = highest

        atr = float(context.atr_dict.get(sym, 0) or 0)
        is_strong_trend = context.trend_dict.get(sym, False)
        current_stage = context.trail_stage_dict.get(sym, 0)

        # ================= 1. 止损条件（触发即全卖） =================
        hit_hard = pnl_ratio <= -context.stop_loss_hard
        hit_atr = atr > 0 and price < (cost - context.atr_stop_mult * atr)

        hit_nav = False
        if context.nav_stop > 0 and total_nav > 0 and price < cost:
            loss_amount = (cost - price) * volume
            hit_nav = loss_amount >= total_nav * context.nav_stop

        if hit_hard or hit_atr or hit_nav:
            close_position(sym)
            context.stop_sent.add(sym)
            context.cool_down_dict[sym] = get_future_trading_date(today_str, 10)

            reason = []
            if hit_hard:
                reason.append(f"硬止损{pnl_ratio * 100:.2f}%")
            if hit_atr:
                reason.append(f"跌破{context.atr_stop_mult}倍ATR")
            if hit_nav:
                reason.append("单笔亏损超净值阈值")
            print(f"{context.now:%Y-%m-%d %H:%M} 触发卖出 {sym}: " + " & ".join(reason))
            continue

        # ================= 2. 动态回撤 + 分批移动止盈 =================
        hit_trailing = False
        sell_ratio = 0.0
        new_stage = current_stage

        if highest > cost * (1.0 + context.trail_trigger):
            max_pnl_ratio = (highest - cost) / cost

            # ---------- 2.1 动态计算允许回撤幅度 ----------
            if max_pnl_ratio < 0.15:
                base_trail_pct = context.trail_pct_level1
            elif max_pnl_ratio < 0.30:
                base_trail_pct = context.trail_pct_level2
            else:
                base_trail_pct = context.trail_pct_level3

            if is_strong_trend:
                base_trail_pct += context.strong_trail_extra

            atr_mult = context.strong_trail_atr if is_strong_trend else context.trail_atr
            atr_line = highest - atr_mult * atr if atr > 0 else 0
            pct_line = highest * (1 - base_trail_pct)

            trigger_line = min(atr_line, pct_line) if atr_line > 0 else pct_line
            trigger_line = max(trigger_line, cost * (1.0 + context.trail_floor))

            # ---------- 2.2 阶梯利润锁定已删除 ----------
            # trigger_line 已由 2.1 的 max(ATR线, 回撤线, 保本地板) 确定

            # ---------- 2.3 分批止盈逻辑 ----------
            if context.enable_partial_trail:
                if current_stage == 0:
                    if max_pnl_ratio >= context.trail_stage2_pnl and price < trigger_line:
                        sell_ratio = context.trail_stage1_ratio + context.trail_stage2_ratio
                        new_stage = 2
                        hit_trailing = True
                    elif max_pnl_ratio >= context.trail_stage1_pnl and price < trigger_line:
                        sell_ratio = context.trail_stage1_ratio
                        new_stage = 1
                        hit_trailing = True

                elif current_stage == 1:
                    stage2_trigger = max(trigger_line, highest * (1 - (base_trail_pct + 0.02)))
                    if max_pnl_ratio >= context.trail_stage2_pnl and price < stage2_trigger:
                        sell_ratio = context.trail_stage2_ratio / (1 - context.trail_stage1_ratio)
                        new_stage = 2
                        hit_trailing = True
                    elif price <= cost * 1.01:
                        sell_ratio = 1.0
                        new_stage = 3
                        hit_trailing = True

                elif current_stage == 2:
                    if price < highest * 0.85 or price <= cost * 1.01:
                        sell_ratio = 1.0
                        new_stage = 3
                        hit_trailing = True

            else:
                if price < trigger_line:
                    sell_ratio = 1.0
                    new_stage = 3
                    hit_trailing = True

        # ---------- 执行止盈 ----------
        if hit_trailing and sell_ratio > 0:
            if sell_ratio >= 1.0:
                close_position(sym)
                context.stop_sent.add(sym)
                context.cool_down_dict[sym] = get_future_trading_date(
                    today_str, context.trail_cool_days)
                print(f"{context.now:%Y-%m-%d %H:%M} 触发卖出 {sym}: "
                      f"移动止盈(最高{highest:.2f},现价{price:.2f},全仓止盈)")
            else:
                close_position_partial(sym, sell_ratio)
                context.trail_stage_dict[sym] = new_stage
                print(f"{context.now:%Y-%m-%d %H:%M} 触发分批止盈 {sym}: "
                      f"最高{highest:.2f},现价{price:.2f},卖出{sell_ratio*100:.0f}%仓位")


# ==========================================
# 模块 9：主调度（月度调仓 + 市场状态）
# ==========================================
def is_first_trading_day(now_str):
    try:
        days = get_trading_dates(exchange='SHSE',
                                 start_date=now_str[:8] + '01',
                                 end_date=now_str)
    except Exception:
        return False
    return bool(days) and str(days[0])[:10] == now_str


def algo(context):
    now = context.now
    now_str = now.strftime('%Y-%m-%d')
    month_key = now.strftime('%Y-%m')

    if context.last_rebalance_month == month_key:
        return
    if not is_first_trading_day(now_str):
        return

    try:
        last_day = get_previous_n_trading_dates(
            exchange='SHSE', date=now_str, n=1)[0]
    except Exception as e:
        print(f"取上一交易日失败: {e}")
        return

    # 市场状态：GLMSDI 宽度 + 短期动量确认
    try:
        refresh_market_state(context, last_day)
    except Exception as e:
        print(f"{now_str} 市场状态刷新失败，默认防御: {e}")
        context.is_bear_market = True

    rebalance_sell(context, last_day)
    context.last_rebalance_month = month_key


# ==========================================
# 模块 10：系统回调
# ==========================================
def on_order_status(context, order):
    if order['status'] in (OrderStatus_Rejected, OrderStatus_Canceled):
        print(f"[订单异常] {order['symbol']} status={order['status']} "
              f"reason={order.get('ord_rej_reason_detail', '')}")


def on_backtest_finished(context, indicator):
    print('*' * 50)
    try:
        bt_start = getattr(context, 'bt_start', None)
        if bt_start is not None:
            span_days = (context.now - bt_start).days
            print(f"回测区间: {bt_start:%Y-%m-%d} ~ {context.now:%Y-%m-%d}"
                  f"（{span_days} 天，约 {span_days / 365.0:.1f} 年）")
            if span_days < 730:
                print("!! 样本不足 2 年，年化/夏普/胜率不具备统计意义，"
                      "请拉长回测区间后重跑")
    except Exception as e:
        print(f"回测区间统计失败: {e}")

        # 获取总收益率和回测天数，计算复利年化
    total_return = indicator.get('pnl_ratio', 0.0)
    bt_start = getattr(context, 'bt_start', context.now)
    span_days = (context.now - bt_start).days
    if span_days > 0:
        # 复利年化公式：(1 + 总收益率) ^ (365 / 天数) - 1
        compound_annual = (1.0 + total_return) ** (365.0 / span_days) - 1.0
    else:
        compound_annual = 0.0

    print(f"累计收益率: {total_return * 100:.2f}%")
    print(f"复利年化: {compound_annual * 100:.2f}%")
    
    mdd = indicator.get('max_drawdown', 0.0)
    print(f"最大回撤: {-abs(mdd) * 100:.2f}%")

    sharp = indicator.get('sharp_ratio', 0.0)
    win = indicator.get('win_ratio', 0.0)
    print(f"夏普比率: {sharp:.2f}")
    print(f"胜率: {win * 100:.2f}%")

    print(f"开仓 {indicator.get('open_count', '-')} 笔 / "
          f"平仓 {indicator.get('close_count', '-')} 笔 / "
          f"胜 {indicator.get('win_count', '-')} 负 {indicator.get('lose_count', '-')}")


if __name__ == '__main__':
    _THIS_FILE = os.path.basename(__file__) if '__file__' in globals() else 'main.py'

    run(strategy_id=os.getenv('GM_STRATEGY_ID', ''),
        filename=_THIS_FILE,
        mode=MODE_BACKTEST,
        token=os.getenv('GM_TOKEN', ''),
        backtest_start_time='2022-01-01 08:00:00',
        backtest_end_time='2026-11-10 16:00:00',
        backtest_initial_cash=1000000,
        backtest_commission_ratio=0.0002,
        backtest_slippage_ratio=0.0001,
        backtest_adjust=ADJUST_PREV,
        )
