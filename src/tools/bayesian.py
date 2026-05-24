"""
Bayesian confidence estimation for hypothesis verification.

Заменяет эмпирическую формулу c = S/(S + 1.5*R) на теоретически обоснованную
Beta-Binomial conjugate posterior (Murphy 2012, ch. 3.3).

Идея:
    Каждое свидетельство — Bernoulli trial: либо подтверждает (success), либо опровергает (failure).
    Параметр истинности гипотезы θ ~ Beta(α, β).
    После n свидетельств posterior θ | data ~ Beta(α + S, β + R).

Преимущества:
    1. Теоретически обоснованная формула (известный prior+likelihood update)
    2. Доверительные интервалы (credible interval) — не только точка
    3. Калибрация — посчитать ECE / Brier score
    4. Гладкость на малых выборках (S=R=0 → 0.5, не 0/0)

Параметры:
    α, β — параметры prior'а:
        α = β = 1     → uniform prior (no preference)
        α = β = 0.5   → Jeffreys prior (минимально информативный, scale-invariant)
        α = 2, β = 3  → информативный — слегка скептичный (априори склонны к отклонению)

Сравнение с λ=1.5:
    Старая формула: c = S / (S + 1.5*R)
        не имеет prior, недетерминирована при S=R=0, штраф λ=1.5 произволен
    Новая формула: c = (α + S) / (α + β + S + R)  с α=1, β=1.5
        эквивалент при низких S+R, но имеет интерпретацию prior'a
"""
import math
from typing import Tuple, Dict


def beta_pdf(x: float, alpha: float, beta: float) -> float:
    """Probability density of Beta(α, β) at x."""
    if x <= 0 or x >= 1:
        return 0.0
    log_b = (math.lgamma(alpha + beta) - math.lgamma(alpha) - math.lgamma(beta)
             + (alpha - 1) * math.log(x) + (beta - 1) * math.log(1 - x))
    return math.exp(log_b)


def beta_cdf(x: float, alpha: float, beta: float) -> float:
    """Cumulative distribution of Beta(α, β) at x — incomplete beta function."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    # Numerical integration via Simpson's rule (sufficient for our needs)
    n_steps = 1000
    dx = x / n_steps
    s = beta_pdf(0.0001, alpha, beta) + beta_pdf(x - 0.0001, alpha, beta)
    for i in range(1, n_steps):
        xi = i * dx
        s += 4 * beta_pdf(xi, alpha, beta) if i % 2 else 2 * beta_pdf(xi, alpha, beta)
    return s * dx / 3


def beta_quantile(p: float, alpha: float, beta: float) -> float:
    """Inverse CDF (quantile) — find x such that CDF(x) = p. Bisection."""
    lo, hi = 1e-6, 1 - 1e-6
    for _ in range(60):
        mid = (lo + hi) / 2
        if beta_cdf(mid, alpha, beta) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def bayesian_confidence(
    S: int,
    R: int,
    alpha_prior: float = 1.0,
    beta_prior: float = 1.5,
) -> Dict:
    """
    Bayesian confidence_score через Beta-Binomial posterior.

    Args:
        S: число подтверждающих свидетельств
        R: число опровергающих свидетельств
        alpha_prior, beta_prior: параметры Beta(α, β) prior'a

    Returns:
        {
            'confidence':      posterior mean E[θ | data]
            'mode':            posterior mode (most likely value)
            'lower_95':        нижняя граница 95% credible interval
            'upper_95':        верхняя граница
            'std':             posterior standard deviation
            'posterior_alpha': updated α
            'posterior_beta':  updated β
        }
    """
    a = alpha_prior + S
    b = beta_prior + R

    # Posterior mean
    mean = a / (a + b)

    # Posterior mode (only valid when α, β > 1)
    if a > 1 and b > 1:
        mode = (a - 1) / (a + b - 2)
    else:
        mode = mean

    # Posterior variance / std
    variance = (a * b) / ((a + b)**2 * (a + b + 1))
    std = math.sqrt(variance)

    # 95% credible interval via beta_quantile
    # Для скорости — приближение через mean ± 2*std (валидно когда posterior approx normal)
    # Более точно: квантили beta_cdf
    if min(S, R) >= 5 or (S + R) >= 20:
        # Используем точные квантили
        lower_95 = beta_quantile(0.025, a, b)
        upper_95 = beta_quantile(0.975, a, b)
    else:
        # Малые выборки — нормальное приближение неточное, всё равно используем quantile
        lower_95 = beta_quantile(0.025, a, b)
        upper_95 = beta_quantile(0.975, a, b)

    return {
        'confidence': round(mean, 4),
        'mode': round(mode, 4),
        'lower_95': round(lower_95, 4),
        'upper_95': round(upper_95, 4),
        'std': round(std, 4),
        'posterior_alpha': round(a, 4),
        'posterior_beta': round(b, 4),
    }


def compare_with_lambda(S: int, R: int, lambda_val: float = 1.5) -> Dict:
    """
    Сравнение Bayesian vs old λ=1.5 формулы.
    """
    old_conf = S / (S + lambda_val * R) if (S + lambda_val * R) > 0 else 0.0

    bayes = bayesian_confidence(S, R, alpha_prior=1.0, beta_prior=lambda_val)

    return {
        'old_lambda_formula': round(old_conf, 4),
        'bayesian_mean': bayes['confidence'],
        'bayesian_ci_95': [bayes['lower_95'], bayes['upper_95']],
        'bayesian_std': bayes['std'],
        'difference': round(abs(old_conf - bayes['confidence']), 4),
    }


def calibration_metrics(predictions: list, gold_labels: list) -> Dict:
    """
    Метрики калибрации:
      - ECE (Expected Calibration Error) — средняя |confidence - accuracy| по бакетам
      - Brier score — Mean Squared Error между predicted prob и true label
      - Reliability per bucket

    Args:
        predictions: список confidence_score [0,1]
        gold_labels: список 0/1 (1 = правильное направление)
    """
    if not predictions or len(predictions) != len(gold_labels):
        return {'ece': None, 'brier': None}

    n = len(predictions)
    brier = sum((p - g)**2 for p, g in zip(predictions, gold_labels)) / n

    # ECE с 10 бакетами
    n_buckets = 10
    buckets = [[] for _ in range(n_buckets)]
    for p, g in zip(predictions, gold_labels):
        idx = min(int(p * n_buckets), n_buckets - 1)
        buckets[idx].append((p, g))

    ece = 0.0
    reliability = []
    for i, b in enumerate(buckets):
        if not b:
            reliability.append({'bucket': i / n_buckets, 'n': 0, 'avg_conf': 0, 'avg_acc': 0})
            continue
        avg_conf = sum(p for p, _ in b) / len(b)
        avg_acc = sum(g for _, g in b) / len(b)
        ece += (len(b) / n) * abs(avg_conf - avg_acc)
        reliability.append({
            'bucket': round((i + 0.5) / n_buckets, 2),
            'n': len(b),
            'avg_conf': round(avg_conf, 4),
            'avg_acc': round(avg_acc, 4),
        })

    return {
        'ece': round(ece, 4),
        'brier_score': round(brier, 4),
        'reliability_curve': reliability,
        'n_predictions': n,
    }


if __name__ == '__main__':
    print('Bayesian confidence module — tests')
    print('=' * 60)

    test_cases = [
        (8, 0, 'Все за'),
        (7, 2, '7 за, 2 против'),
        (5, 5, 'Равенство'),
        (0, 8, 'Все против'),
        (6, 1, 'Типичный confirmed'),
        (0, 0, 'Нет данных (0/0 в старой формуле)'),
        (1, 0, 'Только 1 свидетельство'),
    ]

    print(f'{"S":3} {"R":3} {"comment":30} {"old λ=1.5":12} {"bayes mean":12} {"95% CI":18}')
    print('-' * 85)
    for S, R, comment in test_cases:
        c = compare_with_lambda(S, R)
        ci = c['bayesian_ci_95']
        print(f'{S:3} {R:3} {comment:30} {c["old_lambda_formula"]:.4f}      '
              f'{c["bayesian_mean"]:.4f}      [{ci[0]:.3f}, {ci[1]:.3f}]')

    print()
    print('Тест калибрации (mock data):')
    preds = [0.9, 0.8, 0.6, 0.4, 0.3, 0.95, 0.7, 0.5, 0.2, 0.1]
    gold  = [1,    1,   1,   0,   0,   1,    1,   0,   0,   0]
    cal = calibration_metrics(preds, gold)
    print(f'  ECE:   {cal["ece"]}')
    print(f'  Brier: {cal["brier_score"]}')
