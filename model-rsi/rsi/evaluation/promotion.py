"""同一题单按正确题集合比较，以有理数精确处理晋级边界。"""
from fractions import Fraction


def fraction(value):
    return Fraction(str(value))


def compare(best, candidate, rules):
    """用同一主评集的题号求保持率。分母为零时没有能力丢失。"""
    n = best["total"]
    before, after = set(best["correct"]), set(candidate["correct"])
    if not n or n != candidate["total"] or max(len(before), len(after)) > n:
        raise ValueError("主评题单数量异常")
    gain = Fraction(100 * (len(after) - len(before)), n)
    kept = len(before & after)
    retention = Fraction(kept, len(before)) if before else Fraction(1)
    reasons = []
    if gain <= 0 or gain < fraction(rules["min_gain_pp"]):
        reasons.append("gain")
    if retention < fraction(rules["min_retention"]):
        reasons.append("retention")
    return dict(promoted=not reasons, reasons=reasons, total=n, before=len(before), after=len(after),
                gain_pp=float(gain), retained=kept, retention=float(retention))


def meets(result, threshold):
    return Fraction(len(result["correct"]), result["total"]) >= fraction(threshold)
