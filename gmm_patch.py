"""Correções do pydynpd para numpy >= 2 (usadas pelos scripts de GMM).

Importar este módulo antes de chamar pydynpd.regression.abond.
"""
import math

import numpy as np

np.in1d = np.isin  # pydynpd usa np.in1d, removido no numpy 2

from scipy import stats  # noqa: E402
import pydynpd.regression as regmod  # noqa: E402
import pydynpd.specification_tests as st  # noqa: E402
from pydynpd.common_functions import lag  # noqa: E402
from pydynpd.info import AR_test_info, hansen_test_info  # noqa: E402
from pydynpd.specification_tests import AR_get_diff_XR  # noqa: E402


# ---- Correções do pydynpd para numpy >= 2 (float() de array 1x1) ----
def hansen_overid_fixed(W2_inv, N, zs, num_instru, num_indep):
    h = np.linalg.multi_dot([zs.transpose(), W2_inv, zs]) * (1.0 / N)
    df = num_instru - num_indep
    crit = stats.chi2.ppf(q=0.95, df=df)
    p = 1 - stats.chi2.cdf(h, df)
    return hansen_test_info(float(np.asarray(h).item()), df, float(np.asarray(p).item()), crit)


def AR_test_fixed(model, zs_list, step, m):
    N = model.N
    z_height = int(model.z_list.shape[0] / N)
    cur = model.step_results[step - 1]
    ori_residual = cur.residual
    r0_height = int(ori_residual.shape[0] / N)
    M_XZ_W, vcov = cur._M_XZ_W, cur.vcov
    diff_x, diff_r = AR_get_diff_XR(model, cur.beta, ori_residual, r0_height)
    r_height = int(diff_r.shape[0] / N)
    x_height = int(diff_x.shape[0] / N)
    out = []
    for j in range(1, m + 1):
        for i in range(N):
            r_i = diff_r[(r_height * i):(r_height * i + r_height), 0:1]
            lag_res = np.ndarray((r_height, 1), dtype=np.float64)
            lag(r_i, lag_res, 1, j, 0)
            lag_res[np.isnan(lag_res)] = 0
            x = diff_x[(x_height * i):(x_height * i + x_height), :]
            d0_t = lag_res.T @ r_i
            d1_t = d0_t @ r_i.T @ lag_res
            EX_t = lag_res.T @ x
            zs = zs_list[(z_height * i):(z_height * i + z_height), :]
            t3_t = zs @ d0_t.T
            if i == 0:
                d0, d1, EX, t3 = d0_t, d1_t, EX_t, t3_t
            else:
                d0 += d0_t; d1 += d1_t; EX += EX_t; t3 += t3_t
        d2 = (-2) * np.linalg.multi_dot([EX, M_XZ_W, t3])
        d3 = np.linalg.multi_dot([EX, vcov, EX.T])
        ar = float(np.asarray(d0).item()) / math.sqrt(float(np.asarray(d1 + d2 + d3).item()))
        out.append(AR_test_info(j, ar, stats.norm.sf(abs(ar)) * 2))
    return out


st.hansen_overid = hansen_overid_fixed
st.AR_test = AR_test_fixed
regmod.tests.hansen_overid = hansen_overid_fixed
regmod.tests.AR_test = AR_test_fixed
