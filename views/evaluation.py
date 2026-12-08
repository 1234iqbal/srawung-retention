import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import MODEL_COLORS, label
from src.ui import page_header, pct, require_model, style_fig

page_header("Evaluasi Model", "Seberapa baik model memprediksi karyawan yang resign, dan kenapa model ini yang dipilih.", crumb="MODEL")
_, m = require_model()

best = m["best_model"]
models = m["models"]
names = list(models)
colors = dict(zip(names, MODEL_COLORS))
ds = m["dataset"]

st.caption(
    f"Data dibagi: **{ds['train_rows']} karyawan untuk belajar** (80%) dan "
    f"**{ds['test_rows']} karyawan untuk ujian** (20%, tidak pernah dilihat model saat belajar). "
    f"Dilatih {m['trained_at']} dengan scikit-learn {m['sklearn_version']}."
)

# ---------------------------------------------------------------------------
# Why not accuracy alone
# ---------------------------------------------------------------------------
with st.container(border=True):
    st.markdown(
        f"""
**Kenapa tidak menilai dari akurasi saja?** Hanya **{pct(ds['attrition_rate'])}** karyawan
yang resign. Model "malas" yang selalu menebak *bertahan* pun sudah dapat akurasi
**{pct(1 - ds['attrition_rate'])}**, padahal tidak mendeteksi satu pun karyawan yang resign.

Karena itu model dipilih berdasarkan:
- **Recall**: dari semua karyawan yang benar-benar resign, berapa persen yang berhasil terdeteksi
- **Precision**: dari semua yang ditebak resign, berapa persen yang benar
- **F1-score**: gabungan seimbang dari recall dan precision ← **dipakai untuk memilih model terbaik**
"""
    )

# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------
st.subheader("Perbandingan 4 model")
rows = []
for name, r in models.items():
    t, cv = r["test"], r["cv"]
    rows.append({
        "Model": ("🏆 " if name == best else "") + name,
        "F1 (cross-validation)": f"{cv['mean']['f1']:.3f} ± {cv['std']['f1']:.3f}",
        "Accuracy": t["accuracy"], "Precision": t["precision"],
        "Recall": t["recall"], "F1": t["f1"], "ROC-AUC": t["roc_auc"],
    })
table = pd.DataFrame(rows)
st.dataframe(
    table.style.format({c: "{:.3f}" for c in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]}),
    hide_index=True, width="stretch",
)
st.caption(
    "Kolom *F1 (cross-validation)* = rata-rata 5 kali latihan-ujian di data belajar (dasar pemilihan model). "
    "Kolom lainnya = hasil pada data ujian."
)
st.success(
    f"**Model terpilih: {best}.** Aturannya: F1 cross-validation tertinggi, dan jika beberapa model "
    f"hampir seri (selisih < {m.get('tie_margin', 0.01)}), dipilih yang paling sederhana karena lebih "
    f"mudah dijelaskan dan lebih kecil risiko overfitting. "
    f"Pada data ujian, model ini mendeteksi **{pct(models[best]['test']['recall'], 0)}** "
    f"karyawan yang benar-benar resign."
)

long = table.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
                  var_name="Metric", value_name="Value")
long["Model"] = long["Model"].str.replace("🏆 ", "", regex=False)
fig = px.bar(long, x="Metric", y="Value", color="Model", barmode="group",
             color_discrete_map=colors, category_orders={"Model": names},
             title="Skor tiap model pada data ujian")
fig.update_traces(hovertemplate="%{fullData.name}<br>%{x}: %{y:.3f}<extra></extra>")
fig.update_yaxes(range=[0, 1], title=None)
fig.update_xaxes(title=None)
fig.update_layout(bargroupgap=0.08)
st.plotly_chart(style_fig(fig, 380), width="stretch")

st.divider()

# ---------------------------------------------------------------------------
# Confusion matrix & ROC
# ---------------------------------------------------------------------------
left, right = st.columns(2, gap="large")
with left:
    choice = st.selectbox("Confusion matrix untuk model", names, index=names.index(best))
    (tn, fp), (fn, tp) = models[choice]["confusion_matrix"]
    z = [[tn, fp], [fn, tp]]
    labels_ = [["Benar: bertahan", "Salah alarm"], ["Terlewat", "Terdeteksi resign"]]
    text = [[f"{labels_[i][j]}<br><b>{z[i][j]}</b>" for j in range(2)] for i in range(2)]
    cm = go.Figure(go.Heatmap(
        z=z, x=["Ditebak bertahan", "Ditebak resign"], y=["Aslinya bertahan", "Aslinya resign"],
        text=text, texttemplate="%{text}", colorscale=[[0, "#cce3fd"], [1, "#1757ac"]],
        showscale=False, xgap=2, ygap=2,
        hovertemplate="%{y} · %{x}<br>%{z} karyawan<extra></extra>",
    ))
    cm.update_yaxes(autorange="reversed")
    st.plotly_chart(style_fig(cm, 320), width="stretch")
    st.markdown(
        f"Dari **{fn + tp}** karyawan yang benar-benar resign di data ujian, "
        f"**{tp} terdeteksi** dan **{fn} terlewat**. "
        f"Ada **{fp}** karyawan yang ditebak resign padahal bertahan (salah alarm)."
    )

with right:
    roc = go.Figure()
    for name in names:
        c = models[name]["roc_curve"]
        roc.add_trace(go.Scatter(
            x=c["fpr"], y=c["tpr"], mode="lines", name=f"{name} ({models[name]['test']['roc_auc']:.2f})",
            line=dict(color=colors[name], width=2),
            hovertemplate="Salah alarm: %{x:.0%}<br>Terdeteksi: %{y:.0%}<extra>" + name + "</extra>",
        ))
    roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Tebakan acak",
                             line=dict(color="gray", dash="dot", width=1), hoverinfo="skip"))
    roc.update_layout(title="Kurva ROC (angka = AUC)")
    roc.update_xaxes(title="Persentase salah alarm", tickformat=".0%")
    roc.update_yaxes(title="Persentase resign terdeteksi", tickformat=".0%")
    style_fig(roc, 420)
    # Legend in the bottom-right corner, the empty area of the ROC curve
    roc.update_layout(margin=dict(t=44), legend=dict(orientation="v", y=0.03, x=0.98,
                      xanchor="right", yanchor="bottom", bgcolor="rgba(255,255,255,0.85)"))
    st.plotly_chart(roc, width="stretch")
    st.caption("Semakin melengkung ke kiri atas, semakin baik. AUC 0,5 = sama dengan menebak acak.")

st.divider()

# ---------------------------------------------------------------------------
# Most important factors
# ---------------------------------------------------------------------------
st.subheader(f"Faktor paling berpengaruh ({best})")
imp = pd.DataFrame(m["importance"]).head(12).iloc[::-1]
imp["factor"] = imp["feature"].map(label)
fig = px.bar(imp, x="importance", y="factor", orientation="h", error_x="std",
             color_discrete_sequence=[MODEL_COLORS[0]])
fig.update_traces(hovertemplate="%{y}<br>Penurunan AUC: %{x:.3f}<extra></extra>")
fig.update_xaxes(title="Penurunan ROC-AUC jika faktor ini diacak")
fig.update_yaxes(title=None)
st.plotly_chart(style_fig(fig, 440), width="stretch")
st.caption(
    "Dihitung dengan *permutation importance*: nilai satu faktor diacak, lalu dilihat seberapa "
    "turun kemampuan model. Semakin turun, semakin penting faktor itu."
)

st.divider()
st.subheader("Pembanding: penelitian terdahulu")
st.markdown(
    "Penelitian di jurnal Edukom (Universitas Negeri Semarang) memakai dataset yang sama dan "
    "melaporkan **akurasi 87,2% dengan Logistic Regression**. Model di sini sengaja dioptimalkan "
    "untuk **recall/F1** (menemukan sebanyak mungkin karyawan yang akan resign), sehingga "
    "akurasinya bisa sedikit lebih rendah, tapi lebih berguna untuk mencegah resign."
)
