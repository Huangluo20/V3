# coding=utf-8
"""
价值蓝筹低波策略 —— 止盈优化实战版
============================================================
核心优化：动态回撤止盈 + 分批止盈 + 止盈冷静期 + ROE年化修复
改动均用 [NEW] / [FIX] 标注
"""

from __future__ import absolute_import

import datetime
import os

import numpy as np
import pandas as pd

from gm.api import *


# ==========================================
# 模块 0-A：上证50 行业映射（申万一级）
# ==========================================
INDUSTRY_MAP = {
'SHSE.600519': '食品饮料',   # 贵州茅台
'SZSE.000858': '食品饮料',   # 五粮液
'SHSE.600809': '食品饮料',   # 山西汾酒
'SHSE.603288': '食品饮料',   # 海天味业
'SHSE.600887': '食品饮料',   # 伊利股份
'SHSE.600036': '银行',       # 招商银行
'SHSE.601398': '银行',       # 工商银行
'SHSE.601988': '银行',       # 中国银行
'SHSE.601288': '银行',       # 农业银行
'SHSE.601166': '银行',       # 兴业银行
'SHSE.601318': '非银金融',   # 中国平安
'SHSE.600030': '非银金融',   # 中信证券
'SHSE.601601': '非银金融',   # 中国太保
'SHSE.601628': '非银金融',   # 中国人寿
'SHSE.600276': '医药生物',   # 恒瑞医药
'SHSE.603259': '医药生物',   # 药明康德
'SHSE.600309': '基础化工',   # 万华化学
'SHSE.601857': '石油石化',   # 中国石油
'SHSE.600028': '石油石化',   # 中国石化
'SHSE.601088': '煤炭',       # 中国神华
'SHSE.600941': '通信',       # 中国移动
'SHSE.601728': '通信',       # 中国电信
'SHSE.601668': '建筑装饰',   # 中国建筑
'SHSE.601390': '建筑装饰',   # 中国中铁
'SHSE.601766': '机械设备',   # 中国中车
'SHSE.600031': '机械设备',   # 三一重工
'SHSE.600690': '家用电器',   # 海尔智家
'SZSE.000333': '家用电器',   # 美的集团
'SZSE.002594': '汽车',       # 比亚迪
'SHSE.601633': '汽车',       # 长城汽车
'SHSE.601012': '电力设备',   # 隆基绿能
'SHSE.601816': '交通运输',   # 京沪高铁
'SHSE.601888': '商贸零售',   # 中国中免
'SHSE.601899': '有色金属',   # 紫金矿业
'SHSE.600019': '钢铁',       # 宝钢股份
'SHSE.600900': '公用事业',   # 长江电力
'SHSE.601985': '公用事业',   # 中国核电
'SHSE.601989': '国防军工',   # 中国重工
}


# ==========================================
# 模块 1：初始化与调度
# ==========================================
def init(context):
    # ---- 策略基础参数 ----
    context.pool_index = 'SHSE.000016'        # 上证50
    context.lookback = 120                    # 波动率/回撤观察窗口(交易日)
    context.holding_num = 4
    context.cash_buffer = 0.12
    context.roe_min = 8.0                     # 加权ROE下限(%)，已自动年化适配季报
    context.industry_max = 2                   # 同行业最多买2只
    context.is_bear_market = True             # 默认开启熊市防御
    context.last_algo_day = None        # 记录最近一次调仓检查的日期
    context.last_risk_day = None        # 记录最近一次风控检查的日期

    # ---- 因子权重 ----
    context.w_vol = 0.20
    context.w_mdd = 0.25
    context.w_roe = 0.20
    context.w_dy = 0.15
    context.w_trend = 0.20                    # 季线趋势权重

    # ---- 季线趋势参数 ----
    context.enable_quarter_trend = True
    context.trend_quarters = 8                # 看最近 8 个"已走完"的季度
    context.trend_min_slope = 0.10            # 8 个季度累计涨幅达到多少算"向上"

    # ---- 基础风控参数 ----
    context.stop_loss_hard = 0.12             # 硬止损：亏 12% 全卖
    context.atr_stop_mult = 4.0               # ATR止损：跌破成本-4*ATR全卖
    context.nav_stop = 0.0                    # 单笔亏损占净值比例止损，0=关闭
    context.trail_trigger = 0.05              # 浮盈 > 8% 才启动移动止盈
       # ---- 【完整参数化】动态止盈核心参数 ----
    context.trail_atr = 3.0                   # 普通股ATR回撤倍数
    context.strong_trail_atr = 4.5            # 强趋势股ATR回撤倍数
    context.trail_floor = 0.02                # 止盈保本地板：最少保住2%利润

    # 动态回撤三档：浮盈越低，允许回撤越大
    context.trail_pct_level1 = 0.10           # 浮盈<15%：允许10%回撤
    context.trail_pct_level2 = 0.08           # 浮盈15%-30%：允许8%回撤
    context.trail_pct_level3 = 0.06           # 浮盈>30%：允许6%回撤
    context.strong_trail_extra = 0.02         # 强趋势股额外放宽的回撤幅度

    # 阶梯利润锁定：浮盈越高，锁定比例越高
    context.lock_pnl_ratio1 = 0.60            # 浮盈≥15%：锁定60%利润
    context.lock_pnl_ratio2 = 0.70            # 浮盈≥25%：锁定70%利润
    context.lock_pnl_ratio3 = 0.75            # 浮盈≥40%：锁定75%利润

    # ---- 分批止盈参数 ----
    context.enable_partial_trail = True       # 开启分批止盈
    context.trail_stage1_pnl = 0.25           # 第一档：浮盈25%触发
    context.trail_stage1_ratio = 0.4          # 第一档：卖出40%仓位
    context.trail_stage2_pnl = 0.40           # 第二档：浮盈40%触发
    context.trail_stage2_ratio = 0.3          # 第二档：再卖30%（累计卖70%）
    context.trail_cool_days = 5              # 完全止盈后冷却交易日数


    # ---- 状态变量 ----
    context.last_rebalance_month = None
    context.pending_buy = None
    context.pending_ready = False
    context.stop_sent = set()                 # 已发止损单的标的
    context.cool_down_dict = {}               # {symbol: 'YYYY-MM-DD'} 标的冷却解禁日期
    context.atr_dict = {}                     # {symbol: 买入时的ATR}
    context.highest_price_dict = {}           # {symbol: 持仓期最高价}
    context.trail_stage_dict = {}             # {symbol: 0/1/2} 止盈阶段：0=未触发/1=卖了第一档/2=卖了第二档
    context.subscribed = set()
    context.bt_start = context.now
    context.trend_dict = {}
    context.is_bottom_rebound = False
    context.rebound_added = False
    context.enable_ma20_filter_auto = True    # MA20过滤开关，牛市开、熊市关
    context.dy_min_hard = 3.0                 # 股息硬性门槛3%
    context.min_candidate_count = 4           # 最少需要几只达标，不够就不买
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
    """
    【FIX 修复】部分平仓，卖出指定比例仓位，自动处理A股整手（100股整数倍）
    ratio: 卖出比例 0~1
    返回实际卖出金额
    """
    # 先获取全部持仓，再过滤出对应标的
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
    # 向下取整到100股，不足100股则全卖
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
    """【NEW】获取从起始日期开始第n个交易日的日期字符串，用于计算冷却期"""
    try:
        # 先取当月剩余交易日
        start_dt = datetime.datetime.strptime(start_date_str, '%Y-%m-%d')
        end_dt = start_dt + datetime.timedelta(days=60)
        dates = get_trading_dates(exchange='SHSE',
                                  start_date=start_date_str,
                                  end_date=end_dt.strftime('%Y-%m-%d'))
        if dates and len(dates) > n:
            return str(dates[n])[:10]
    except Exception:
        pass
    # 接口失败用自然日兜底：20个交易日≈30自然日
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


def industry_of(symbol):
    return INDUSTRY_MAP.get(symbol, '其他')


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

    # ========== 第二层：MA20趋势过滤（自动牛熊切换） ==========
    is_bear = getattr(context, 'is_bear_market', True)
    trend_filter_pool = []
    for sym in pool:
        # 熊市模式自动跳过MA20过滤，不追短期趋势，优先基本面
        if context.enable_ma20_filter_auto and is_bear:
            trend_filter_pool.append(sym)
            continue
        
        # 牛市模式保留MA20过滤，避免左侧接飞刀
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
        if current_price >= ma20:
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

    # 获取基本面数据
    fund = get_fundamentals_pt(price_pool, last_day)
    dy_map = get_dividend_yield_pt(price_pool, last_day)

    # ========== 第三层：ROE硬门槛 + 年化处理 ==========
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

        # ROE年化适配季报
        rpt_type = f.get('rpt_type', 4)
        if rpt_type == 3:          # 一季报
            roe = roe * 4
        elif rpt_type == 5:        # 中报
            roe = roe * 2
        elif rpt_type == 9:        # 三季报
            roe = roe * 4 / 3

        if roe >= context.roe_min:
            roe_qualified.append(sym)
            roe_raw.append((sym, roe))

    if not roe_qualified:
        print("ROE 筛选后无候选（检查财务接口是否有权限/是否返回 0）")
        return []

    # ========== 第三层补：股息率硬门槛（严格执行，不放宽） ==========
    final_qualified = []
    dy_raw_final = []
    for sym in roe_qualified:
        dy = dy_map.get(sym)
        if dy is not None and dy >= context.dy_min_hard:
            final_qualified.append(sym)
            dy_raw_final.append((sym, dy))

    # 达标标的不足最低要求 → 直接返回空，本月不调仓、不买入
    if len(final_qualified) < context.min_candidate_count:
        print(f"股息率≥{context.dy_min_hard}% 标的不足{context.min_candidate_count}只（仅{len(final_qualified)}只），本月跳过调仓")
        return []

    # ========== 第四层：多因子打分排序 ==========
    vol_score = percentile_score([(s, v) for s, v in vol_raw if s in final_qualified],
                                 reverse=True)
    mdd_score = percentile_score([(s, v) for s, v in mdd_raw if s in final_qualified],
                                 reverse=False)
    roe_score = percentile_score([(s, v) for s, v in roe_raw if s in final_qualified],
                                 reverse=False)

    scores = {'vol': vol_score, 'mdd': mdd_score, 'roe': roe_score}
    weights = {'vol': context.w_vol, 'mdd': context.w_mdd, 'roe': context.w_roe}

    # 股息率因子：硬门槛后仍保留打分，区分高低
    if len(dy_raw_final) >= max(3, len(final_qualified) // 3):
        scores['dy'] = percentile_score(dy_raw_final, reverse=False)
        weights['dy'] = context.w_dy
    else:
        print(f"股息率样本不足({len(dy_raw_final)}/{len(final_qualified)})，本次不参与打分")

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
    selected = []
    industry_count = {}
    for sym, score in ranked:
        ind = industry_of(sym)
        if ind != '其他' and industry_count.get(ind, 0) >= context.industry_max:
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
    # 【NEW】过滤冷却期内的标的，止盈/止损后一段时间内不买回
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

    # 熊市防御截断
    if getattr(context, 'is_bear_market', True):
        filtered = filtered[:2]
        print(f"{context.now:%Y-%m-%d} 熊市防御：调仓名单截断至前 {len(filtered)} 只")

    context.pending_buy = filtered
    context.pending_ready = False

    for p in valid_positions():
        if p['symbol'] not in filtered:
            close_position(p['symbol'])
            print(f"{context.now:%Y-%m-%d %H:%M} 卖出调出: {p['symbol']}")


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
    nav = float(cash.get('nav', 0) or 0)
    available = float(cash.get('available', 0) or 0)

    # 动态仓位控制
    is_bear = getattr(context, 'is_bear_market', True)
    if is_bear:
        target_exposure = nav * 0.40
        dynamic_holding_num = len(to_buy)
    else:
        target_exposure = nav * (1.0 - context.cash_buffer)
        dynamic_holding_num = len(to_buy)
    if dynamic_holding_num == 0:
        return

    hold_value = max(0.0, nav - available)
    budget = min(max(0.0, target_exposure - hold_value), available)
    per_symbol = target_exposure / dynamic_holding_num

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

        # 【NEW】买入时重置止盈阶段与跟踪数据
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
# 模块 8：日线风控（核心优化：动态回撤+分批止盈）
# ==========================================
def check_risk(context):
    """每天 14:50 执行风控检查"""
    positions = valid_positions()
    if not positions:
        return

    total_nav = float(context.account().cash.get('nav', 0) or 0)
    today_str = _today_str(context)
    held = {p['symbol'] for p in positions}

    # 清理不在持仓中的标记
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

        # T+1 规则：当日买入不可卖出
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

        # 更新持仓最高价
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
            # 止损后冷却10个交易日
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

        # ================= 2. 【参数化】动态回撤+分批移动止盈 =================
        hit_trailing = False
        sell_ratio = 0.0
        new_stage = current_stage

        if highest > cost * (1.0 + context.trail_trigger):
            max_pnl_ratio = (highest - cost) / cost

            # ---------- 2.1 动态计算允许回撤幅度（全部从context读取） ----------
            if max_pnl_ratio < 0.15:
                base_trail_pct = context.trail_pct_level1
            elif max_pnl_ratio < 0.30:
                base_trail_pct = context.trail_pct_level2
            else:
                base_trail_pct = context.trail_pct_level3

            # 强趋势股额外放宽回撤
            if is_strong_trend:
                base_trail_pct += context.strong_trail_extra

            # ATR回撤线
            atr_mult = context.strong_trail_atr if is_strong_trend else context.trail_atr
            atr_line = highest - atr_mult * atr if atr > 0 else 0
            pct_line = highest * (1 - base_trail_pct)

            # 取更宽松的线（两条都跌破才触发），避免正常波动洗出
            trigger_line = min(atr_line, pct_line) if atr_line > 0 else pct_line
            # 保本地板：绝不亏着卖
            trigger_line = max(trigger_line, cost * (1.0 + context.trail_floor))

            # ---------- 2.2 阶梯利润锁定（全部从context读取） ----------
            if max_pnl_ratio >= 0.15:
                trigger_line = max(trigger_line, cost * (1.0 + max_pnl_ratio * context.lock_pnl_ratio1))
            if max_pnl_ratio >= 0.25:
                trigger_line = max(trigger_line, cost * (1.0 + max_pnl_ratio * context.lock_pnl_ratio2))
            if max_pnl_ratio >= 0.40:
                trigger_line = max(trigger_line, cost * (1.0 + max_pnl_ratio * context.lock_pnl_ratio3))

            # ---------- 2.3 分批止盈逻辑 ----------
            if context.enable_partial_trail:
                # 阶段0：未触发过止盈
                if current_stage == 0:
                    # 达到第二档阈值，直接跳级卖70%
                    if max_pnl_ratio >= context.trail_stage2_pnl and price < trigger_line:
                        sell_ratio = context.trail_stage1_ratio + context.trail_stage2_ratio
                        new_stage = 2
                        hit_trailing = True
                    # 达到第一档阈值，卖40%
                    elif max_pnl_ratio >= context.trail_stage1_pnl and price < trigger_line:
                        sell_ratio = context.trail_stage1_ratio
                        new_stage = 1
                        hit_trailing = True

                # 阶段1：已卖第一档，剩余仓位用稍宽的止盈
                elif current_stage == 1:
                    # 剩余仓位回撤阈值放宽2%
                    stage2_trigger = max(trigger_line, highest * (1 - (base_trail_pct + 0.02)))
                    if max_pnl_ratio >= context.trail_stage2_pnl and price < stage2_trigger:
                        # 再卖30%，剩30%
                        sell_ratio = context.trail_stage2_ratio / (1 - context.trail_stage1_ratio)
                        new_stage = 2
                        hit_trailing = True
                    # 跌破成本线清仓剩余仓位
                    elif price <= cost * 1.01:
                        sell_ratio = 1.0
                        new_stage = 3
                        hit_trailing = True

                # 阶段2：只剩30%鱼尾仓位，极宽止盈
                elif current_stage == 2:
                    if price < highest * 0.85 or price <= cost * 1.01:
                        sell_ratio = 1.0
                        new_stage = 3
                        hit_trailing = True

            # 不开分批止盈则一次性全卖
            else:
                if price < trigger_line:
                    sell_ratio = 1.0
                    new_stage = 3
                    hit_trailing = True


        # ---------- 执行止盈 ----------
        if hit_trailing and sell_ratio > 0:
            if sell_ratio >= 1.0:
                # 全卖：进入冷却期
                close_position(sym)
                context.stop_sent.add(sym)
                context.cool_down_dict[sym] = get_future_trading_date(
                    today_str, context.trail_cool_days)
                print(f"{context.now:%Y-%m-%d %H:%M} 触发卖出 {sym}: "
                      f"移动止盈(最高{highest:.2f},现价{price:.2f},全仓止盈)")
            else:
                # 部分卖：更新阶段，不进冷却期
                close_position_partial(sym, sell_ratio)
                context.trail_stage_dict[sym] = new_stage
                print(f"{context.now:%Y-%m-%d %H:%M} 触发分批止盈 {sym}: "
                      f"最高{highest:.2f},现价{price:.2f},卖出{sell_ratio*100:.0f}%仓位")


# ==========================================
# 模块 9：主调度（月度调仓+牛熊判断）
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

    # 大盘200日均线牛熊判断
    try:
        index_bars = history_n(symbol=context.pool_index, frequency='1d', count=200,
                               fields='close', adjust=ADJUST_PREV,
                               end_time=last_day, df=True)
        is_bear_market = False
        if index_bars is not None and len(index_bars) >= 200:
            ma100 = index_bars['close'].mean()
            current_index = index_bars['close'].iloc[-1]
            if current_index < ma100:
                is_bear_market = True
                print(f"{now_str} 【警告】上证50 ({current_index:.2f}) 跌破 200日均线 ({ma100:.2f})，触发熊市防御！")
            else:
                print(f"{now_str} 【正常】上证50 在 200日均线之上，满仓运行。")
        else:
            is_bear_market = True
            print(f"{now_str} 大盘均线数据不足200天，默认半仓防御运行。")
        context.is_bear_market = is_bear_market
    except Exception as e:
        print(f"{now_str} 获取大盘均线失败，默认半仓防御运行: {e}")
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

    specs = (('pnl_ratio_annual', '年化收益', True),
             ('max_drawdown', '最大回撤', True),
             ('sharp_ratio', '夏普比率', False),
             ('win_ratio', '胜率', True))
    for key, label, is_pct in specs:
        v = indicator.get(key)
        if v is None:
            continue
        if is_pct:
            print(f"{label}: {v * 100:.2f}%")
        else:
            print(f"{label}: {v:.2f}")

    print(f"开仓 {indicator.get('open_count', '-')} 笔 / "
          f"平仓 {indicator.get('close_count', '-')} 笔 / "
          f"胜 {indicator.get('win_count', '-')} 负 {indicator.get('lose_count', '-')}")


if __name__ == '__main__':
    _THIS_FILE = os.path.basename(__file__) if '__file__' in globals() else 'main.py'
 
    # ⚠ 不要把 token 写进代码/仓库：这个 token 等于你的账户凭证，请立刻重置。
    run(strategy_id=os.getenv('GM_STRATEGY_ID', ''),
        filename=_THIS_FILE,
        mode=MODE_BACKTEST,#MODE_BACKTEST,MODE_LIVE
        token=os.getenv('GM_TOKEN', ''),
        # 回测参数建议显式写清楚，否则用的是默认值，结果不可复现
        backtest_start_time='2021-01-01 08:00:00',
        backtest_end_time='2024-12-31 16:00:00',
        backtest_initial_cash=1000000,
        backtest_commission_ratio=0.0002,
        backtest_slippage_ratio=0.0001,
        backtest_adjust=ADJUST_PREV,
        )
