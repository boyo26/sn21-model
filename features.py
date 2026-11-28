"""SN21 episode -> flat numeric feature dict. Stdlib + math only (runs in the sandbox).

Deterministic: no sets in output order, no clock, no randomness.
"""
import math
import re

NAN = float("nan")


def _f(x, default=NAN):
    try:
        if x is None or isinstance(x, bool):
            return float(x) if isinstance(x, bool) else default
        v = float(x)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _band(s):
    """'20-50%' -> 35, '<1%' -> 0.5, '50%+' -> 75, '1-10' -> 5.5, '0' -> 0, 'p20-30' -> 25."""
    if s is None:
        return NAN
    if isinstance(s, (int, float)):
        return float(s)
    t = str(s).strip().lower().replace("%", "")
    if re.match(r"p\d", t):
        t = t[1:]
    m = re.fullmatch(r"(-?[\d.]+)\s*(?:-|\.\.)\s*(-?[\d.]+)", t)
    if m:
        return (float(m.group(1)) + float(m.group(2))) / 2
    m = re.fullmatch(r"<\s*(-?[\d.]+)", t)
    if m:
        return float(m.group(1)) / 2 if float(m.group(1)) > 0 else float(m.group(1)) * 1.5
    m = re.fullmatch(r"(-?[\d.]+)\s*\+", t)
    if m:
        return float(m.group(1)) * 1.5 if float(m.group(1)) > 0 else float(m.group(1))
    m = re.fullmatch(r"(-?[\d.]+)", t)
    if m:
        return float(m.group(1))
    return NAN


_OUTCOME_BAND = {"<-50": -0.7, "-50..-20": -0.35, "-20..-5": -0.12, "-5..+5": 0.0,
                 "+5..+20": 0.12, "+20..+50": 0.35, "+50+": 0.7}
_DAYS_SINCE = {"0-1": 0.5, "2-7": 4.5, "8-30": 19, "31-90": 60, "none_in_90d": 120}


def _outcome_band(s):
    if not s:
        return NAN
    return _OUTCOME_BAND.get(str(s).replace("%", ""), NAN)


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else NAN


def _std(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return NAN
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def _ratio(a, b):
    if a != a or b != b:
        return NAN
    if b == 0:
        return NAN if a == 0 else 10.0
    return max(min(a / b, 10.0), -10.0)


def _cat(s):
    """Stable small hash for a category string (deterministic, not Python hash())."""
    if s is None:
        return NAN
    h = 0
    for ch in str(s):
        h = (h * 131 + ord(ch)) % 1000003
    return float(h)


def series_feats(prefix, arr, out):
    a = [(_f(x, 0.0)) for x in (arr or [])]
    if not a:
        return
    b28 = _mean(a[-28:])
    out[prefix + "_b28"] = b28
    out[prefix + "_log_b28"] = math.log1p(max(b28, 0.0)) if b28 == b28 else NAN
    out[prefix + "_r7"] = _ratio(_mean(a[-7:]), b28)
    out[prefix + "_r14"] = _ratio(_mean(a[-14:]), b28)
    out[prefix + "_r3"] = _ratio(_mean(a[-3:]), b28)
    out[prefix + "_r1"] = _ratio(a[-1], b28)
    out[prefix + "_rprev"] = _ratio(_mean(a[-56:-28]), b28) if len(a) >= 56 else NAN
    out[prefix + "_cv28"] = _ratio(_std(a[-28:]), b28)
    out[prefix + "_zero28"] = float(sum(1 for x in a[-28:] if x == 0))
    out[prefix + "_zero7"] = float(sum(1 for x in a[-7:] if x == 0))


def episode_features(ep):
    """ep = served episode: {episode_id, transition_key, payload, ...} or a bare payload."""
    p = ep.get("payload") if isinstance(ep.get("payload"), dict) else ep
    tk = ep.get("transition_key") or ((p.get("action_bundle") or {}).get("bundle_summary") or {}).get("transition_key") or ""
    # live baskets since ~11-13 carry SHARED_NEGATIVE_KEYWORD_* changes that never occur in the
    # training data; map them to the nearest known type (live outcomes of both look alike)
    tk = str(tk).replace("SHARED_NEGATIVE_KEYWORD", "NEGATIVE_KEYWORD")
    out = {}
    fam = str(tk).split(":")[0]
    out["tk_family"] = _cat(fam)
    out["tk_full"] = _cat(tk)
    parts = str(tk).split(":")
    out["tk_sub1"] = _cat(parts[1]) if len(parts) > 1 else NAN
    out["tk_sub2"] = _cat(parts[2]) if len(parts) > 2 else NAN

    meta = p.get("episode_metadata") or {}
    out["resolution"] = {"high": 2.0, "medium": 1.0, "low": 0.0}.get(meta.get("measurement_resolution"), NAN)
    env = meta.get("environmental_context") or {}
    for k in ("auction_pressure_trend", "seasonality_index", "spend_volatility_cv", "week_over_week_delta"):
        out["env_" + k] = _f(env.get(k))
    ws, we = str(meta.get("action_window_start") or ""), str(meta.get("action_window_end") or "")
    out["window_hours"] = NAN
    try:
        from datetime import datetime
        d0 = datetime.fromisoformat(ws.replace("Z", "+00:00"))
        d1 = datetime.fromisoformat(we.replace("Z", "+00:00"))
        out["window_hours"] = (d1 - d0).total_seconds() / 3600
        out["weekday"] = float(d1.weekday())
        out["month"] = float(d1.month)
        out["hour"] = float(d1.hour)
    except (ValueError, TypeError):
        pass

    st = p.get("account_state") or {}
    out["account_type"] = _cat(st.get("account_type"))
    out["spend_bucket"] = _cat(st.get("spend_bucket"))
    out["signal_class"] = _cat(st.get("signal_class"))
    out["tracking"] = _cat(st.get("tracking_reliability"))
    out["currency"] = _cat(st.get("currency_code"))
    gb = st.get("goal_basis") or {}
    out["goal_value"] = 1.0 if gb.get("basis") == "conversion_value" else 0.0
    out["goal_guarded"] = 1.0 if gb.get("guarded") else 0.0
    out["goal_source"] = _cat(gb.get("source"))
    pc = st.get("portfolio_context") or {}
    out["active_campaigns"] = _f(pc.get("active_campaign_count"))
    out["log_monthly_spend"] = math.log1p(max(_f(pc.get("total_monthly_spend_micros"), 0.0), 0.0) / 1e6)
    h = st.get("health") or {}
    out["compliance"] = _f(h.get("compliance_score"))
    out["issues"] = _f(h.get("issues_count"))
    out["n_archetypes"] = float(len(st.get("archetypes") or []))

    prof = p.get("account_profile") or {}
    vel = prof.get("velocity") or {}
    out["vel_per_day"] = _f(vel.get("changes_per_active_day"))
    out["vel_count"] = _f(vel.get("change_count"))
    out["vel_band"] = _cat(vel.get("velocity_band"))
    out["vertical"] = _cat((prof.get("vertical") or {}).get("top_level"))

    cm = p.get("campaign_metadata") or []
    cm0 = cm[0] if cm else {}
    out["bid_strategy"] = _cat(cm0.get("bid_strategy_type"))
    out["campaign_type"] = _cat(cm0.get("campaign_type"))
    out["campaign_status"] = _cat(cm0.get("status"))

    ab = p.get("action_bundle") or {}
    acts = ab.get("actions") or []
    out["n_actions"] = float(len(acts))
    bs = ab.get("bundle_summary") or {}
    for k in ("net_capacity_delta", "net_efficiency_delta", "max_risk_score", "weighted_impact_ratio"):
        out["bs_" + k] = _f(bs.get(k))
    out["bs_destructive"] = 1.0 if bs.get("has_destructive") else 0.0
    out["bs_improvement"] = 1.0 if bs.get("has_improvement") else 0.0
    sm = bs.get("source_mix") or {}
    tot = _f(sm.get("user"), 0) + _f(sm.get("system"), 0)
    out["src_user_share"] = _f(sm.get("user"), 0) / tot if tot else NAN

    # main action magnitudes (first action of each kind)
    bud_prev = bud_new = 0.0
    seen = {}
    for a in acts:
        t = a.get("type") or ""
        m = a.get("magnitude") or {}
        if t == "BUDGET_CHANGE" and m.get("previous_amount_micros") is not None and m.get("new_amount_micros") is not None:
            bud_prev += _f(m.get("previous_amount_micros"), 0.0)
            bud_new += _f(m.get("new_amount_micros"), 0.0)
        if t in seen:
            continue
        seen[t] = a
    out["budget_log_ratio"] = math.log(bud_new / bud_prev) if bud_prev > 0 and bud_new > 0 else NAN
    out["budget_prev_daily"] = bud_prev / 1e6 if bud_prev > 0 else NAN
    a = seen.get("BUDGET_CHANGE")
    if a:
        m = a.get("magnitude") or {}
        out["budget_spend_change_pct"] = _f(m.get("spend_change_pct"))
    a = seen.get("TARGET_VALUE_CHANGE")
    if a:
        m = a.get("magnitude") or {}
        out["tgt_change_pct"] = _f(m.get("target_change_pct"))
        out["tgt_vs_current_pct"] = _f(m.get("target_vs_current_pct"))
        out["tgt_metric_roas"] = 1.0 if m.get("metric") == "ROAS" else 0.0
        out["tgt_change_type"] = _cat(m.get("change_type"))
    a = seen.get("BID_STRATEGY_CHANGE")
    if a:
        m = a.get("magnitude") or {}
        out["bid_from"] = _cat(m.get("from"))
        out["bid_to"] = _cat(m.get("to"))
        out["bid_learning_days"] = _f(m.get("learning_period_days"))
    a = seen.get("CAMPAIGN_PAUSE")
    if a:
        m = a.get("magnitude") or {}
        out["pause_spend_change_pct"] = _f(m.get("spend_change_pct"))
    a0 = acts[0] if acts else {}
    br = a0.get("blast_radius") or {}
    for k in ("conversion_contribution", "impression_contribution", "spend_contribution", "impact_ratio", "sibling_campaign_count", "entity_count"):
        out["br_" + k] = _f(br.get(k))
    out["risk_tier"] = _cat(a0.get("risk_tier"))
    out["impact_class"] = _cat(a0.get("impact_class"))
    out["entity_level"] = _cat(a0.get("entity_level"))
    for key in ("BUDGET_CHANGE", "NEGATIVE_KEYWORD_ADD", "KEYWORD_ADD", "AD_CREATE", "ASSET_CHANGE", "CRITERION_CHANGE",
                "CAMPAIGN_PAUSE", "TARGET_VALUE_CHANGE", "KEYWORD_PAUSE", "AD_EDIT"):
        out["n_" + key] = float(sum(1 for x in acts
                                    if str(x.get("type") or "").replace("SHARED_NEGATIVE_KEYWORD", "NEGATIVE_KEYWORD") == key))

    # pre-window series of the changed campaign (+ derived efficiency)
    pw = p.get("pre_window") or {}
    camps = pw.get("campaigns") or {}
    c = next(iter(camps.values()), {}) if camps else {}
    cost = [(_f(x, 0.0)) / 1e6 for x in (c.get("cost_micros") or [])]
    conv = [_f(x, 0.0) for x in (c.get("conversions") or [])]
    val = [(_f(x, 0.0)) / 1e6 for x in (c.get("conversion_value_micros") or [])]
    series_feats("cost", cost, out)
    series_feats("conv", conv, out)
    series_feats("val", val, out)
    series_feats("clicks", c.get("clicks"), out)
    series_feats("impr", c.get("impressions"), out)
    isr = [_f(x) for x in (c.get("impression_share") or [])]
    isr = [x for x in isr if x == x]
    out["is_b28"] = _mean(isr[-28:]) if isr else NAN
    out["is_r7"] = _ratio(_mean(isr[-7:]), _mean(isr[-28:])) if isr else NAN
    if cost and conv:
        c28, v28 = sum(cost[-28:]), sum(conv[-28:])
        c7, v7 = sum(cost[-7:]), sum(conv[-7:])
        out["cpa28"] = c28 / v28 if v28 > 0 else NAN
        out["cpa_r7"] = _ratio(c7 / v7, c28 / v28) if v7 > 0 and v28 > 0 else NAN
        out["exp_conv_7"] = v28 / 28 * 7
        out["exp_conv_28"] = v28
        out["roas28"] = sum(val[-28:]) / c28 if c28 > 0 and val else NAN
        if out.get("budget_prev_daily", NAN) == out.get("budget_prev_daily", NAN) and out.get("budget_prev_daily"):
            out["budget_util7"] = _ratio(c7 / 7, out["budget_prev_daily"])
            out["budget_util28"] = _ratio(c28 / 28, out["budget_prev_daily"])
    agg = pw.get("account_aggregates") or {}
    for k in ("avg_cpa_micros", "avg_daily_conversions", "avg_daily_spend_micros", "avg_roas", "conversion_cv", "cpc_trend",
              "impression_share_trend", "spend_cv"):
        v = _f(agg.get(k))
        out["agg_" + k] = math.log1p(max(v, 0) / 1e6) if k.endswith("micros") and v == v else v
    if cost and out.get("agg_avg_daily_spend_micros") == out.get("agg_avg_daily_spend_micros"):
        acc = math.expm1(out["agg_avg_daily_spend_micros"])
        out["camp_share_of_acct"] = _ratio(_mean(cost[-28:]), acc) if acc > 0 else NAN

    cc = ab.get("change_context") or {}
    out["cc_coverage"] = _cat(cc.get("coverage"))
    acct = cc.get("account") or {}
    out["campaigns_band"] = _band(acct.get("campaigns_band"))
    touched = next((x for x in (acct.get("campaigns") or []) if x.get("touched")), None) or {}
    out["t_cost_share"] = _band(touched.get("cost_share"))
    out["t_conv_share"] = _band(touched.get("conversion_share"))
    wci = [x for x in (touched.get("weekly_cost_index") or []) if isinstance(x, (int, float))]
    if wci:
        out["wci_last"] = wci[-1]
        out["wci_last2_vs_rest"] = _ratio(_mean(wci[-2:]), _mean(wci[:-2])) if len(wci) > 2 else NAN
    tag = cc.get("touched_ad_group") or {}
    out["tag_cost_share"] = _band(tag.get("cost_share")) if tag else NAN
    out["tag_conv_share"] = _band(tag.get("conversion_share")) if tag else NAN
    out["touched_ag_band"] = _band(cc.get("touched_ad_groups_band"))
    hist = cc.get("history") or {}
    ha = hist.get("account") or {}
    out["h_acct_30d"] = _band(ha.get("changes_30d"))
    out["h_acct_90d"] = _band(ha.get("changes_90d"))
    out["h_camp_90d"] = _band(hist.get("campaign_changes_90d"))
    hb = (hist.get("campaign") or {}).get("budget") or {}
    out["h_budget_30d"] = _band(hb.get("changes_30d"))
    out["h_budget_since"] = _DAYS_SINCE.get(hb.get("days_since_last"), NAN)
    conc = hist.get("concurrent") or {}
    out["h_concurrent"] = sum(_band(v) for v in conc.values() if _band(v) == _band(v)) if conc else 0.0
    po = hist.get("prior_outcomes") or []
    if po:
        out["po_cost"] = _outcome_band(po[0].get("cost"))
        out["po_conv"] = _outcome_band(po[0].get("conversions"))
        out["po_eff"] = _outcome_band(po[0].get("efficiency"))
        out["po_same_type"] = 1.0 if str(po[0].get("change")) == fam else 0.0
    sea = cc.get("seasonality") or {}
    ci = sea.get("cost_index_12m") or []
    vi = sea.get("conversions_index_12m") or []
    out["sea_months"] = _f(sea.get("months_with_data"))
    out["sea_age"] = _cat(sea.get("campaign_age"))
    if ci:
        out["sea_cost_ly"] = _f(ci[0])
        out["sea_cost_last"] = _f(ci[-1])
    if vi:
        out["sea_conv_ly"] = _f(vi[0])
        out["sea_conv_last"] = _f(vi[-1])
    for k in ("same_month_last_year", "next_month_last_year"):
        v = sea.get(k)
        if isinstance(v, dict):
            out["sea_" + k + "_cost"] = _f(v.get("cost_index"))
    co = cc.get("cohort") or {}
    out["co_cvr"] = _band(co.get("conversion_rate"))
    out["co_cpa"] = _band(co.get("cpa"))
    out["co_ctr"] = _band(co.get("ctr"))
    geo = cc.get("geo") or {}
    out["geo_area"] = _cat(geo.get("area_type"))
    d0 = a0.get("descriptor") or {}
    out["desc_kind"] = _cat(d0.get("kind"))
    out["desc_match"] = _cat(d0.get("match_type"))
    out["desc_brand"] = _cat(d0.get("brand_context"))
    fp = d0.get("footprint") or {}
    out["neg_cost_share"] = _band(fp.get("cost_share")) if fp else NAN
    out["neg_conv_share"] = _band(fp.get("conversions_share")) if fp else NAN
    if fam == "COMPOSITE":
        # From the run of 2026-12-01 each action inside a combined bundle carries its own type and
        # magnitude (and bundle_summary / risk fields follow them). Training data has the old form,
        # so per-action fields of combined bundles are dropped in both training and live use.
        for k in list(out):
            if (k.startswith(("budget_", "tgt_", "bid_from", "bid_to", "bid_learning", "pause_", "br_", "desc_", "neg_", "bs_"))
                    or k in ("risk_tier", "impact_class")
                    or (k.startswith("n_") and k not in ("n_actions", "n_archetypes"))):
                out[k] = NAN
    return out
