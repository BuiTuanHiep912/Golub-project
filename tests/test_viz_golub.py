"""Kiểm thử hình F11, F12 (TV1, công việc 2.1)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src.viz_golub import confusion_counts, plot_golub_test, plot_ps_by_source


@pytest.fixture
def ps():
    # 6 mẫu giả: đủ 2 tập, 2 lớp, có 1 mẫu sai và 1 mẫu uncertain
    return pd.DataFrame({
        "true":   ["ALL", "AML", "ALL", "AML", "ALL", "AML"],
        "pred":   ["ALL", "AML", "ALL", "ALL", "uncertain", "AML"],
        "ps":     [0.9, 0.8, 0.7, 0.31, 0.1, 0.6],
        "set":    ["loocv", "loocv", "test", "test", "test", "test"],
        "source": ["DFCI", "CALGB", "DFCI", "CCG", "DFCI", "St-Jude"],
    }, index=pd.Index([1, 2, 40, 66, 67, 60], name="sample_id"))


def test_confusion_counts_du_o_va_tong(ps):
    cm = confusion_counts(ps)
    assert list(cm.index) == ["ALL", "AML"]
    assert list(cm.columns) == ["ALL", "AML", "uncertain"]   # luôn có cột uncertain dù bằng 0
    assert cm.to_numpy().sum() == len(ps)
    assert cm.loc["AML", "ALL"] == 1 and cm.loc["ALL", "uncertain"] == 1


@pytest.mark.parametrize("mode", ["report", "slide"])
def test_ve_duoc_hai_che_do(ps, mode):
    test = ps[ps["set"] == "test"]
    totals = pd.DataFrame({"V_ALL": [5.0, 2.1, 3.0, 1.0], "V_AML": [1.0, 1.1, 2.9, 4.0]}, index=test.index)
    for fig in (plot_golub_test(test, totals, mode=mode), plot_ps_by_source(ps, mode=mode)):
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


def test_bao_loi_khi_lech_sample_id(ps):
    test = ps[ps["set"] == "test"]
    totals = pd.DataFrame({"V_ALL": [1.0] * 4, "V_AML": [1.0] * 4}, index=[1, 2, 3, 4])
    with pytest.raises(ValueError, match="cùng sample_id"):
        plot_golub_test(test, totals)


def test_bao_loi_khi_thieu_cot(ps):
    with pytest.raises(ValueError, match="thiếu cột"):
        plot_ps_by_source(ps.drop(columns="source"))
