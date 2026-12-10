"""Plotly chart factory. Every figure goes through `_style` so fonts, colours, tooltips and
light/dark handling stay consistent across the whole app."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from . import theme
from .data import MIN_SEGMENT

INDIGO, TEAL, RED, AMBER, BLUE, SLATE = (theme.INDIGO, theme.TEAL, theme.RED, theme.AMBER,
                                          theme.BLUE, theme.SLATE)


def _style(fig: go.Figure, title: str = "", subtitle: str = "", height: int = 340,
           legend: bool = False) -> go.Figure:
    t = theme.tokens()
    title_cfg = {}
    if title:
        title_cfg = dict(text=title, x=0, xanchor="left", y=0.97, yanchor="top",
                         font=dict(size=15, color=t.text, family=theme.FONT))
        if subtitle:
            title_cfg["subtitle"] = dict(text=subtitle, font=dict(size=12, color=t.muted))
    fig.update_layout(
        title=title_cfg, height=height,
        margin=dict(l=6, r=10, t=(74 if subtitle else 52) if title else 14, b=48 if legend else 8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=theme.FONT, color=t.text, size=12),
        hoverlabel=dict(bgcolor=t.card, bordercolor=t.border, font=dict(color=t.text, family=theme.FONT, size=12)),
        showlegend=legend,
        legend=dict(orientation="h", yref="container", yanchor="bottom", y=0.0, xanchor="center", x=0.5,
                    title_text="", font=dict(size=12), itemsizing="constant"),
        colorway=[INDIGO, TEAL, AMBER, BLUE, RED, SLATE],
        bargap=0.28,
    )
    axis = dict(gridcolor=t.grid, zerolinecolor=t.grid, linecolor=t.grid, ticks="", automargin=True,
                title_font=dict(size=12, color=t.muted), tickfont=dict(size=11, color=t.muted))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def _pct_axis(top: float) -> dict:
    """Percent axis that never labels ticks above 100%."""
    step = 20 if top > 60 else 10 if top > 30 else 5
    ticks = [v for v in range(0, int(min(top, 100)) + 1, step)]
    return dict(range=[0, top], tickvals=ticks, ticktext=[f"{v}%" for v in ticks])


def _pct(v: float) -> str:
    return f"{v:.1%}"


# ----------------------------------------------------------------------------
# Overview
# ----------------------------------------------------------------------------
def donut_outcome(n_repaid: int, n_default: int, title: str, subtitle: str = "") -> go.Figure:
    t = theme.tokens()
    total = n_repaid + n_default
    fig = go.Figure(go.Pie(
        labels=["Repaid", "Defaulted"], values=[n_repaid, n_default], hole=0.68, sort=False,
        marker=dict(colors=[theme.COLOR_REPAID, theme.COLOR_DEFAULT], line=dict(color=t.card, width=3)),
        textinfo="none", direction="clockwise",
        hovertemplate="<b>%{label}</b><br>%{value:,} loans · %{percent}<extra></extra>"))
    fig.add_annotation(text=f"<b style='font-size:26px'>{n_default / total:.1%}</b><br>"
                            f"<span style='font-size:12px;color:{t.muted}'>default rate</span>",
                       showarrow=False, x=0.5, y=0.5, font=dict(color=t.text))
    _style(fig, title, subtitle, height=340, legend=True)
    return fig


def count_bar(df: pd.DataFrame, x: str, title: str, subtitle: str = "", horizontal: bool = False,
              height: int = 340) -> go.Figure:
    """Loan counts per category. `df` must have columns [x, loans]."""
    d = df.sort_values("loans", ascending=True) if horizontal else df
    kw = dict(x=d["loans"], y=d[x], orientation="h") if horizontal else dict(x=d[x].astype(str), y=d["loans"])
    fig = go.Figure(go.Bar(
        **kw, marker=dict(color=INDIGO, cornerradius=4),
        text=d["loans"], texttemplate="%{text:,}", textposition="outside", cliponaxis=False,
        textfont=dict(size=11),
        hovertemplate="<b>%{y}</b><br>%{x:,} loans<extra></extra>" if horizontal
        else "<b>%{x}</b><br>%{y:,} loans<extra></extra>"))
    _style(fig, title, subtitle, height=height)
    if horizontal:
        fig.update_xaxes(showgrid=True, tickformat=",", range=[0, d["loans"].max() * 1.18])
        fig.update_yaxes(showgrid=False)
    else:
        fig.update_yaxes(tickformat=",", range=[0, d["loans"].max() * 1.15])
        fig.update_xaxes(showgrid=False, type="category")
    return fig


def rate_bar(seg: pd.DataFrame, x: str, avg: float, title: str, subtitle: str = "",
             horizontal: bool = False, height: int = 340) -> go.Figure:
    """Default rate per segment. `seg` needs [x, loans, defaults, rate]. Small segments are faded."""
    d = seg.sort_values("rate", ascending=True) if horizontal else seg
    opacity = np.where(d["loans"] < MIN_SEGMENT, 0.3, 1.0)
    rates = d["rate"] * 100
    custom = np.column_stack([d["loans"], d["defaults"]])
    common = dict(marker=dict(color=INDIGO, opacity=opacity, cornerradius=4), customdata=custom,
                  text=[_pct(r) for r in d["rate"]], textposition="outside", cliponaxis=False,
                  textfont=dict(size=11))
    if horizontal:
        fig = go.Figure(go.Bar(x=rates, y=d[x].astype(str), orientation="h", **common,
                               hovertemplate="<b>%{y}</b><br>Default rate: %{x:.1f}%<br>"
                                             "Loans: %{customdata[0]:,}<br>Defaults: %{customdata[1]:,}<extra></extra>"))
        fig.add_vline(x=avg * 100, line_dash="dash", line_color=AMBER, line_width=1.6)
        fig.update_xaxes(**_pct_axis(max(rates.max(), avg * 100) * 1.2))
        fig.update_yaxes(showgrid=False)
    else:
        fig = go.Figure(go.Bar(x=d[x].astype(str), y=rates, **common,
                               hovertemplate="<b>%{x}</b><br>Default rate: %{y:.1f}%<br>"
                                             "Loans: %{customdata[0]:,}<br>Defaults: %{customdata[1]:,}<extra></extra>"))
        fig.add_hline(y=avg * 100, line_dash="dash", line_color=AMBER, line_width=1.6)
        fig.update_yaxes(**_pct_axis(max(rates.max(), avg * 100) * 1.22))
        fig.update_xaxes(showgrid=False, type="category")
    _style(fig, title, subtitle, height=height)
    return fig


def stacked_hist(df: pd.DataFrame, col: str, bin_size: float, upper: float, title: str,
                 subtitle: str = "", prefix: str = "$", height: int = 340) -> go.Figure:
    d = df[df[col] <= upper]
    fig = go.Figure()
    for label, color in [("Repaid", theme.COLOR_REPAID), ("Defaulted", theme.COLOR_DEFAULT)]:
        fig.add_trace(go.Histogram(
            x=d.loc[d["outcome"] == label, col], name=label, marker=dict(color=color),
            xbins=dict(start=0, end=upper, size=bin_size), hovertemplate=f"{label}<br>{prefix}%{{x}}<br>%{{y:,}} loans<extra></extra>"))
    fig.update_layout(barmode="stack", bargap=0.04)
    _style(fig, title, subtitle, height=height, legend=True)
    fig.update_xaxes(tickprefix=prefix, tickformat=",", showgrid=False)
    fig.update_yaxes(tickformat=",", title="Loans")
    return fig


# ----------------------------------------------------------------------------
# Analytics
# ----------------------------------------------------------------------------
def scatter_loan_income(df: pd.DataFrame, title: str, subtitle: str = "", n: int = 4000,
                        height: int = 420) -> go.Figure:
    d = df.sample(min(n, len(df)), random_state=7)
    fig = go.Figure()
    for label, color in [("Repaid", theme.COLOR_REPAID), ("Defaulted", theme.COLOR_DEFAULT)]:
        s = d[d["outcome"] == label]
        fig.add_trace(go.Scatter(
            x=s["person_income"], y=s["loan_amnt"], mode="markers", name=label,
            marker=dict(size=5.5, color=color, opacity=0.55, line=dict(width=0)),
            customdata=np.column_stack([s["loan_percent_income"], s["loan_grade"].astype(str), s["intent_label"]]),
            hovertemplate=f"<b>{label}</b><br>Income: $%{{x:,.0f}}<br>Loan: $%{{y:,.0f}}<br>"
                          "Loan-to-income: %{customdata[0]:.0%}<br>Grade %{customdata[1]} · %{customdata[2]}<extra></extra>"))
    _style(fig, title, subtitle, height=height, legend=True)
    fig.update_xaxes(type="log", tickprefix="$", title="Annual income (log scale)", showgrid=True)
    fig.update_yaxes(tickprefix="$", tickformat=",", title="Loan amount")
    return fig


def rate_line(seg: pd.DataFrame, x: str, avg: float, title: str, subtitle: str = "",
              x_title: str = "", height: int = 360) -> go.Figure:
    """Default rate across an ordered x. Marker area is proportional to number of loans."""
    size = 8 + 26 * np.sqrt(seg["loans"] / seg["loans"].max())
    opacity = np.where(seg["loans"] < MIN_SEGMENT, 0.3, 1.0)
    fig = go.Figure(go.Scatter(
        x=seg[x].astype(str) if seg[x].dtype.name == "category" else seg[x], y=seg["rate"] * 100,
        mode="lines+markers", line=dict(color=INDIGO, width=2.4),
        marker=dict(size=size, color=INDIGO, opacity=opacity, line=dict(color=theme.tokens().card, width=1.5)),
        customdata=np.column_stack([seg["loans"], seg["defaults"]]),
        hovertemplate="<b>%{x}</b><br>Default rate: %{y:.1f}%<br>Loans: %{customdata[0]:,}<br>"
                      "Defaults: %{customdata[1]:,}<extra></extra>"))
    fig.add_hline(y=avg * 100, line_dash="dash", line_color=AMBER, line_width=1.6)
    _style(fig, title, subtitle, height=height)
    fig.update_yaxes(ticksuffix="%", title="Default rate", rangemode="tozero")
    fig.update_xaxes(title=x_title, showgrid=False)
    return fig


def overlay_hist(df: pd.DataFrame, col: str, title: str, subtitle: str = "", nbins: int = 36,
                 suffix: str = "%", height: int = 340) -> go.Figure:
    fig = go.Figure()
    for label, color in [("Repaid", theme.COLOR_REPAID), ("Defaulted", theme.COLOR_DEFAULT)]:
        s = df.loc[df["outcome"] == label, col].dropna()
        fig.add_trace(go.Histogram(x=s, name=label, marker=dict(color=color), opacity=0.62, nbinsx=nbins,
                                   histnorm="percent",
                                   hovertemplate=f"{label}<br>%{{x}}{suffix}<br>%{{y:.1f}}% of group<extra></extra>"))
    fig.update_layout(barmode="overlay", bargap=0.03)
    _style(fig, title, subtitle, height=height, legend=True)
    fig.update_xaxes(ticksuffix=suffix, showgrid=False, title=col)
    fig.update_yaxes(ticksuffix="%", title="Share of group")
    return fig


def heatmap_rates(df: pd.DataFrame, row: str, col: str, title: str, subtitle: str = "",
                  height: int = 400) -> go.Figure:
    g = df.groupby([row, col], observed=True)["loan_status"].agg(loans="size", rate="mean").reset_index()
    rate = g.pivot(index=row, columns=col, values="rate") * 100
    loans = g.pivot(index=row, columns=col, values="loans")
    rate = rate.where(loans >= MIN_SEGMENT)
    text = rate.map(lambda v: "" if pd.isna(v) else f"{v:.0f}%")
    fig = go.Figure(go.Heatmap(
        z=rate.values, x=[str(c) for c in rate.columns], y=[str(r) for r in rate.index],
        text=text.values, texttemplate="%{text}", customdata=loans.values,
        colorscale=[[0, "#EEF2FF"], [0.5, "#818CF8"], [1, "#3730A3"]], xgap=3, ygap=3,
        colorbar=dict(title=dict(text="Default<br>rate", font=dict(size=11)), ticksuffix="%", thickness=12, len=0.85),
        hovertemplate=f"{row}: %{{y}}<br>{col}: %{{x}}<br>Default rate: %{{z:.1f}}%<br>Loans: %{{customdata:,}}<extra></extra>",
        hoverongaps=False))
    _style(fig, title, subtitle, height=height)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, side="bottom")
    return fig


def box_by_group(df: pd.DataFrame, x: str, y: str, title: str, subtitle: str = "",
                 y_title: str = "", y_prefix: str = "", y_suffix: str = "", height: int = 380) -> go.Figure:
    fig = go.Figure()
    for label, color in [("Repaid", theme.COLOR_REPAID), ("Defaulted", theme.COLOR_DEFAULT)]:
        s = df[df["outcome"] == label]
        fig.add_trace(go.Box(x=s[x].astype(str), y=s[y], name=label, marker=dict(color=color),
                             line=dict(width=1.4), boxpoints=False, fillcolor=color + "55"))
    fig.update_layout(boxmode="group", boxgap=0.25)
    _style(fig, title, subtitle, height=height, legend=True)
    fig.update_yaxes(title=y_title, tickprefix=y_prefix, ticksuffix=y_suffix)
    fig.update_xaxes(showgrid=False)
    return fig


# ----------------------------------------------------------------------------
# Model performance
# ----------------------------------------------------------------------------
MODEL_COLORS = {"Logistic Regression": SLATE, "XGBoost (tuned)": BLUE, "Calibrated XGBoost": INDIGO}


def model_comparison(metrics: dict, names: dict, title: str, subtitle: str = "") -> go.Figure:
    cats = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"),
            ("f1", "F1"), ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")]
    fig = go.Figure()
    for key, label in names.items():
        row = metrics[key]
        fig.add_trace(go.Bar(
            name=label, x=[c[1] for c in cats], y=[row[c[0]] * 100 for c in cats],
            marker=dict(color=MODEL_COLORS[label], cornerradius=3),
            hovertemplate=f"<b>{label}</b><br>%{{x}}: %{{y:.2f}}%<extra></extra>"))
    fig.update_layout(barmode="group", bargap=0.22, bargroupgap=0.06)
    _style(fig, title, subtitle, height=380, legend=True)
    fig.update_yaxes(range=[0, 105], ticksuffix="%")
    fig.update_xaxes(showgrid=False)
    return fig


def single_metric_bars(values: dict, title: str, subtitle: str, fmt: str, best: str,
                       height: int = 300) -> go.Figure:
    """values: {model label: value}. `best` is the label to highlight."""
    labels = list(values)
    colors = [MODEL_COLORS[l] if l == best else SLATE + "88" for l in labels]
    fig = go.Figure(go.Bar(
        x=labels, y=[values[l] for l in labels], marker=dict(color=colors, cornerradius=4),
        text=[format(values[l], fmt) for l in labels], textposition="outside", cliponaxis=False,
        hovertemplate="<b>%{x}</b><br>%{text}<extra></extra>"))
    _style(fig, title, subtitle, height=height)
    fig.update_yaxes(range=[0, max(values.values()) * 1.2], showgrid=True)
    fig.update_xaxes(showgrid=False)
    return fig


def confusion_heatmap(c: dict, title: str, subtitle: str = "", height: int = 380) -> go.Figure:
    t = theme.tokens()
    z = [[c["tn"], c["fp"]], [c["fn"], c["tp"]]]
    row_tot = [c["tn"] + c["fp"], c["fn"] + c["tp"]]
    text = [[f"<b>{z[i][j]:,}</b><br>{z[i][j] / row_tot[i]:.1%} of actual" for j in range(2)] for i in range(2)]
    names = [["True negative", "False positive"], ["False negative", "True positive"]]
    fig = go.Figure(go.Heatmap(
        z=[[np.log10(v + 1) for v in r] for r in z],  # log colour scale so small cells stay visible
        x=["Predicted: Repaid", "Predicted: Default"], y=["Actual: Repaid", "Actual: Default"],
        text=text, texttemplate="%{text}", customdata=names, showscale=False, xgap=4, ygap=4,
        colorscale=[[0, "#EEF2FF"], [0.55, "#818CF8"], [1, "#3730A3"]],
        textfont=dict(size=13),
        hovertemplate="%{customdata}<extra></extra>"))
    _style(fig, title, subtitle, height=height)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, side="top")
    return fig


def roc_curve_fig(y: np.ndarray, proba: np.ndarray, op: dict, auc: float, title: str,
                  subtitle: str = "") -> go.Figure:
    fpr, tpr, _ = roc_curve(y, proba)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=SLATE, dash="dash", width=1.2),
                             name="Random guess", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", line=dict(color=INDIGO, width=2.6), name=f"Model (AUC {auc:.3f})",
                             fill="tozeroy", fillcolor="rgba(79,70,229,.10)",
                             hovertemplate="False-positive rate: %{x:.1%}<br>True-positive rate: %{y:.1%}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[op["fp"] / (op["fp"] + op["tn"])], y=[op["tp"] / (op["tp"] + op["fn"])],
                             mode="markers", name=f"Operating point (t = {op['threshold']:.2f})",
                             marker=dict(size=13, color=AMBER, symbol="star", line=dict(color="#fff", width=1)),
                             hovertemplate="Chosen threshold<br>FPR %{x:.1%} · TPR %{y:.1%}<extra></extra>"))
    _style(fig, title, subtitle, height=400, legend=True)
    fig.update_xaxes(title="False-positive rate", tickformat=".0%", range=[0, 1])
    fig.update_yaxes(title="True-positive rate (recall)", tickformat=".0%", range=[0, 1.02])
    return fig


def pr_curve_fig(y: np.ndarray, proba: np.ndarray, op: dict, ap: float, title: str,
                 subtitle: str = "") -> go.Figure:
    prec, rec, _ = precision_recall_curve(y, proba)
    base = float(np.mean(y))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[base, base], mode="lines", line=dict(color=SLATE, dash="dash", width=1.2),
                             name=f"No-skill ({base:.1%})", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=rec, y=prec, mode="lines", line=dict(color=TEAL, width=2.6), name=f"Model (AP {ap:.3f})",
                             fill="tozeroy", fillcolor="rgba(20,184,166,.10)",
                             hovertemplate="Recall: %{x:.1%}<br>Precision: %{y:.1%}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[op["tp"] / (op["tp"] + op["fn"])], y=[op["tp"] / (op["tp"] + op["fp"])],
                             mode="markers", name=f"Operating point (t = {op['threshold']:.2f})",
                             marker=dict(size=13, color=AMBER, symbol="star", line=dict(color="#fff", width=1)),
                             hovertemplate="Chosen threshold<br>Recall %{x:.1%} · Precision %{y:.1%}<extra></extra>"))
    _style(fig, title, subtitle, height=400, legend=True)
    fig.update_xaxes(title="Recall", tickformat=".0%", range=[0, 1])
    fig.update_yaxes(title="Precision", tickformat=".0%", range=[0, 1.02])
    return fig


def calibration_fig(y: np.ndarray, proba: np.ndarray, title: str, subtitle: str = "") -> go.Figure:
    frac, mean = calibration_curve(y, proba, n_bins=10)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=SLATE, dash="dash", width=1.2),
                             name="Perfectly calibrated", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=mean, y=frac, mode="lines+markers", name="Calibrated XGBoost",
                             line=dict(color=INDIGO, width=2.4), marker=dict(size=9, color=INDIGO),
                             hovertemplate="Predicted: %{x:.1%}<br>Observed default rate: %{y:.1%}<extra></extra>"))
    _style(fig, title, subtitle, height=380, legend=True)
    fig.update_xaxes(title="Mean predicted probability", tickformat=".0%", range=[0, 1])
    fig.update_yaxes(title="Observed default rate", tickformat=".0%", range=[0, 1.02])
    return fig


def threshold_cost_fig(sweep: pd.DataFrame, threshold: float, cost_label: str, title: str,
                       subtitle: str = "") -> go.Figure:
    fig = go.Figure(go.Scatter(x=sweep["threshold"], y=sweep["cost"], mode="lines", name="Expected cost",
                               line=dict(color=INDIGO, width=2.6),
                               hovertemplate="Threshold %{x:.2f}<br>Cost %{y:,.0f}<extra></extra>"))
    fig.add_vline(x=threshold, line_dash="dash", line_color=AMBER, line_width=1.8,
                  annotation_text=f"Chosen {threshold:.2f}", annotation_font=dict(color=AMBER, size=11),
                  annotation_position="top right")
    _style(fig, title, subtitle, height=340)
    fig.update_xaxes(title="Decision threshold", range=[0, 1], showgrid=False)
    fig.update_yaxes(title=cost_label, tickformat=",")
    return fig


def threshold_tradeoff_fig(sweep: pd.DataFrame, threshold: float, title: str, subtitle: str = "") -> go.Figure:
    fig = go.Figure()
    for col, label, color in [("recall", "Recall", TEAL), ("precision", "Precision", INDIGO), ("f1", "F1", AMBER)]:
        fig.add_trace(go.Scatter(x=sweep["threshold"], y=sweep[col], mode="lines", name=label,
                                 line=dict(color=color, width=2.4),
                                 hovertemplate=f"{label}: %{{y:.1%}}<extra>t=%{{x:.2f}}</extra>"))
    fig.add_vline(x=threshold, line_dash="dash", line_color=SLATE, line_width=1.6)
    _style(fig, title, subtitle, height=340, legend=True)
    fig.update_xaxes(title="Decision threshold", range=[0, 1], showgrid=False)
    fig.update_yaxes(tickformat=".0%", range=[0, 1.02])
    return fig


# ----------------------------------------------------------------------------
# Prediction page
# ----------------------------------------------------------------------------
def risk_gauge(prob: float, threshold: float, color: str) -> go.Figure:
    t = theme.tokens()
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=prob * 100,
        number=dict(suffix="%", valueformat=".1f", font=dict(size=46, color=t.text, family=theme.FONT)),
        title=dict(text="Predicted default probability", font=dict(size=13, color=t.muted)),
        gauge=dict(
            axis=dict(range=[0, 100], tickvals=[0, 25, 50, 75, 100], ticksuffix="%",
                      tickfont=dict(size=11, color=t.muted), tickcolor=t.grid),
            bar=dict(color=color, thickness=0.34), bgcolor="rgba(0,0,0,0)", borderwidth=0,
            steps=[dict(range=[0, threshold * 50], color=theme.TEAL + "33"),
                   dict(range=[threshold * 50, threshold * 100], color=theme.AMBER + "40"),
                   dict(range=[threshold * 100, 100], color=theme.RED + "22")],
            threshold=dict(line=dict(color=t.text, width=3), thickness=0.85, value=threshold * 100))))
    fig.update_layout(height=270, margin=dict(l=46, r=46, t=44, b=6), paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=theme.FONT, color=t.text))
    return fig


def contribution_bars(pairs: list[tuple[str, float]], title: str, subtitle: str = "") -> go.Figure:
    """Signed log-odds contributions; red raises default risk, teal lowers it."""
    d = list(reversed(pairs))  # so the largest is on top
    vals = [v for _, v in d]
    fig = go.Figure(go.Bar(
        x=vals, y=[n for n, _ in d], orientation="h",
        marker=dict(color=[RED if v > 0 else TEAL for v in vals], cornerradius=4),
        text=[f"{v:+.2f}" for v in vals], textposition="outside", cliponaxis=False, textfont=dict(size=11),
        customdata=["raises default risk" if v > 0 else "lowers default risk" for v in vals],
        hovertemplate="<b>%{y}</b><br>Contribution: %{x:+.3f} log-odds<br>%{customdata}<extra></extra>"))
    m = max(abs(v) for v in vals) or 1
    _style(fig, title, subtitle, height=max(290, 56 * len(d) + 90))
    fig.add_vline(x=0, line_color=theme.tokens().muted, line_width=1)
    fig.update_xaxes(range=[-m * 1.35, m * 1.35], title="Contribution to risk score (log-odds)", showgrid=True,
                     zeroline=False)
    fig.update_yaxes(showgrid=False)
    return fig
