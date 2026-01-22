import joblib
import numpy as np
import pandas as pd
import gradio as gr
import matplotlib

matplotlib.use("Agg")  # Force non-interactive backend for thread safety
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import dice_ml
from sklearn.metrics import classification_report, confusion_matrix

# ============================================================
# 0) Load model + assets
# ============================================================
best_model = joblib.load("models/best_model.joblib")
assets = joblib.load("models/app_assets.joblib")

X_train = assets["X_train"]
y_train = assets["y_train"]
X_test = assets["X_test"]
y_test = assets["y_test"]

num_cols = assets["num_cols"]
cat_cols = assets["cat_cols"]
feature_names = assets["feature_names"]
feature_cols = X_train.columns.tolist()

# ============================================================
# 1) Configuration & Questions
# ============================================================
cat_unknown_cols = ["thal", "slope"]
cat_unknown_cols = [c for c in cat_unknown_cols if c in feature_cols]
cat_mode_cols = [c for c in cat_cols if c not in cat_unknown_cols and c in feature_cols]
BOOL_LIKE_COLS = [c for c in ["fbs", "exang"] if c in feature_cols]

# Treat cp as non-actionable based on your design choice
NON_ACTIONABLE = ["age", "sex", "cp"]
NON_ACTIONABLE = [c for c in NON_ACTIONABLE if c in feature_cols]
ACTIONABLE = [c for c in feature_cols if c not in NON_ACTIONABLE]

ROLE_QUESTION = {
    "Clinician": "Why is THIS patient predicted as high-risk/low-risk, and does it match clinical reasoning?",
    "Patient": "What can I change to lower my heart disease risk?",
    "Governance/Auditor": "Is the model transparent, safe, and fair enough for deployment and audit?",
    "Engineer": "When/why does the model fail, and what features drive predictions/errors?",
}


def build_role_focus_box(role: str):
    q_text = ROLE_QUESTION.get(role, "")
    return f"""
<div style="
    padding: 12px 14px;
    border-radius: 14px;
    border: 1px solid rgba(160,160,160,0.25);
    background: rgba(255,255,255,0.03);
    font-size: 15px;
">
<b>Stakeholder Focus:</b><br>
<span style="opacity:0.95;">{q_text}</span>
</div>
"""


# ============================================================
# 2) Minimal option cards (stable HTML only for CF)
# ============================================================
OPTION_CARD_MIN_HEIGHT_PX = 190


def html_card(title: str, body_html: str, min_height_px: int = 0):
    min_h = (
        f"min-height: {min_height_px}px;" if min_height_px and min_height_px > 0 else ""
    )
    return f"""
<div style="
    padding: 12px 14px;
    border-radius: 14px;
    border: 1px solid rgba(160,160,160,0.22);
    background: rgba(255,255,255,0.025);
    font-size: 14px;
    {min_h}
">
<div style="font-weight:600; margin-bottom:6px;">{title}</div>
<div style="opacity:0.95;">
{body_html}
</div>
</div>
"""


def bullet_list_html(lines):
    if not lines:
        return "<ul><li>No items found.</li></ul>"
    lis = "".join([f"<li>{x}</li>" for x in lines])
    return (
        f"<ul style='margin-top:6px; margin-bottom:0px; padding-left:18px;'>{lis}</ul>"
    )


# ============================================================
# 3) Helper Functions
# ============================================================
def normalize_bool_like_columns(df):
    df = df.copy()
    for col in BOOL_LIKE_COLS:
        if col in df.columns:

            def _norm(x):
                if pd.isna(x):
                    return x
                s = str(x).strip().lower()
                if s in ["true", "1", "yes"]:
                    return "True"
                if s in ["false", "0", "no"]:
                    return "False"
                return str(x)

            df[col] = df[col].map(_norm)
    return df


def impute_instance_row(row_df):
    row_df = row_df.copy()
    for col in num_cols:
        if col in row_df.columns:
            row_df[col] = row_df[col].fillna(X_train[col].median())
    for col in cat_unknown_cols:
        if col in row_df.columns:
            row_df[col] = row_df[col].astype("object").fillna("unknown")
    for col in cat_mode_cols:
        if col in row_df.columns:
            row_df[col] = row_df[col].astype("object").fillna(X_train[col].mode()[0])
    row_df = normalize_bool_like_columns(row_df)
    return row_df


def enforce_numeric_types(df, num_cols):
    df = df.copy()
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def get_feature_value(shap_name, inputs_dict):
    if shap_name in inputs_dict:
        return inputs_dict[shap_name]
    for key in inputs_dict.keys():
        if shap_name.startswith(str(key) + "_"):
            return inputs_dict[key]
    return "N/A"


# ============================================================
# 4) DiCE & SHAP Setup
# ============================================================
dice_df = X_train.copy()
dice_df["target"] = y_train.values
dice_df_imputed = dice_df.copy()

for col in num_cols:
    dice_df_imputed[col] = dice_df_imputed[col].fillna(X_train[col].median())
for col in cat_unknown_cols:
    dice_df_imputed[col] = dice_df_imputed[col].astype("object").fillna("unknown")
for col in cat_mode_cols:
    dice_df_imputed[col] = (
        dice_df_imputed[col].astype("object").fillna(X_train[col].mode()[0])
    )
dice_df_imputed = normalize_bool_like_columns(dice_df_imputed)

d = dice_ml.Data(
    dataframe=dice_df_imputed,
    continuous_features=num_cols,
    categorical_features=[c for c in cat_cols if c in dice_df_imputed.columns],
    outcome_name="target",
)
m = dice_ml.Model(model=best_model, backend="sklearn")
dice = dice_ml.Dice(d, m, method="random")

prep = best_model.named_steps["preprocessor"]
clf = best_model.named_steps["classifier"]
explainer = shap.TreeExplainer(clf)
X_test_transformed = prep.transform(X_test)
global_shap_values = explainer.shap_values(X_test_transformed)


# ============================================================
# 5) Performance Metrics
# ============================================================
def generate_performance_plots():
    y_pred = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig = plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix (Test Set)")
    plt.tight_layout()
    cm_plot = plt.gcf()
    plt.close()

    report = classification_report(y_test, y_pred, output_dict=True)
    report_df = pd.DataFrame(report).transpose().reset_index()
    report_df = report_df.round(2)

    return cm_plot, report_df


perf_fig, perf_df = generate_performance_plots()


# ============================================================
# 6) Counterfactual table highlight: unchanged -> "-"
# ============================================================
def highlight_changes(original_df, cf_df):
    if cf_df is None or cf_df.empty:
        return cf_df

    display_df = cf_df.copy().astype(object)
    original_row = original_df.iloc[0]

    for i in range(len(display_df)):
        for col in feature_cols:
            val_cf = str(display_df.iloc[i][col])
            val_orig = str(original_row[col])

            try:
                if float(val_cf) == float(val_orig):
                    display_df.at[i, col] = "-"
            except:
                if val_cf == val_orig:
                    display_df.at[i, col] = "-"

    return display_df


# ============================================================
# 7) Text Generators (Stable Markdown)
# ============================================================
def generate_prediction_summary_md(risk_level, proba):
    return (
        f"- **Risk Classification:** {risk_level}\n"
        f"- **Predicted Probability (Disease=1):** {proba:.2%}"
    )


def generate_local_logic_md(role, shap_vals, current_inputs):
    if role == "Patient":
        return ""

    feats = []
    for i, name in enumerate(feature_names):
        val_shap = shap_vals[i]
        val_input = get_feature_value(name, current_inputs)
        feats.append((name, val_shap, val_input))

    increasing = sorted(
        [f for f in feats if f[1] > 0], key=lambda x: x[1], reverse=True
    )[:3]
    decreasing = sorted([f for f in feats if f[1] < 0], key=lambda x: x[1])[:3]

    inc_lines = [
        f"- **{name}** (= {inp}) → **+{shp:.3f}**" for name, shp, inp in increasing
    ]
    dec_lines = [
        f"- **{name}** (= {inp}) → **{shp:.3f}**" for name, shp, inp in decreasing
    ]

    inc_block = "#### Factors Increasing Risk (+SHAP)\n" + "\n".join(inc_lines)
    dec_block = "#### Factors Decreasing Risk (-SHAP)\n" + "\n".join(dec_lines)

    return inc_block + "\n\n" + dec_block


def generate_global_logic_md(role):
    if role not in ["Engineer", "Governance/Auditor"]:
        return ""

    global_impact = np.abs(global_shap_values).mean(axis=0)
    feats = list(zip(feature_names, global_impact))
    top_drivers = sorted(feats, key=lambda x: x[1], reverse=True)[:5]

    lines = [f"- **{name}** → mean |SHAP| = **{val:.3f}**" for name, val in top_drivers]

    msg = "Top drivers across the dataset:\n"
    msg += "\n".join(lines)
    return msg


def generate_counterfactual_intro_md(risk_level):
    if risk_level == "HIGH RISK":
        return "These are actionable changes that could flip the prediction to **No Disease (0)**."
    return "You are currently **Low Risk**, but these changes could flip the prediction to **Disease (1)**."


# ============================================================
# 8) Counterfactual Option Cards (keep as HTML - stable)
# ============================================================
def build_option_card_from_cf(row, current_inputs, option_number):
    changes = []
    for col in ACTIONABLE:
        curr_val = current_inputs.get(col, "N/A")
        new_val = row[col]

        if str(new_val).lower() == "unknown" or curr_val == "N/A":
            continue

        is_diff = False
        direction = "change"
        curr_disp = str(curr_val)
        new_disp = str(new_val)

        try:
            c_float = float(curr_val)
            n_float = float(new_val)
            if abs(c_float - n_float) > 0.01:
                is_diff = True
                direction = "decrease" if n_float < c_float else "increase"
                curr_disp = f"{c_float:.1f}"
                new_disp = f"{n_float:.1f}"
        except:
            if str(curr_val) != str(new_val):
                is_diff = True
                direction = "switch"

        if is_diff:
            changes.append(
                f"<b>{col}</b>: {direction} from <code>{curr_disp}</code> to <code>{new_disp}</code>"
            )

    if not changes:
        return html_card(
            f"Option {option_number}",
            "No actionable changes were found.",
            min_height_px=OPTION_CARD_MIN_HEIGHT_PX,
        )

    return html_card(
        f"Option {option_number}",
        bullet_list_html(changes),
        min_height_px=OPTION_CARD_MIN_HEIGHT_PX,
    )


def generate_action_plan_option_cards(role, cf_df, current_inputs, k: int):
    if role == "Governance/Auditor":
        return [""] * 5

    if cf_df is None or cf_df.empty:
        empty = html_card(
            "No counterfactuals found",
            "DiCE did not return valid counterfactual examples.",
            min_height_px=OPTION_CARD_MIN_HEIGHT_PX,
        )
        return [empty, "", "", "", ""]

    k = int(k)
    k = max(1, min(5, k))

    cf_df = cf_df.astype(object).reset_index(drop=True)

    cards = [""] * 5
    for i in range(min(k, len(cf_df))):
        cards[i] = build_option_card_from_cf(cf_df.iloc[i], current_inputs, i + 1)

    for j in range(k, 5):
        cards[j] = ""

    return cards


# ============================================================
# 9) Main Predict Wrapper
# ============================================================
def predict_and_explain(role, total_cfs, *vals):
    row_dict = {feature_cols[i]: vals[i] for i in range(len(feature_cols))}
    X_user = pd.DataFrame([row_dict])
    X_user = impute_instance_row(X_user)
    X_user = enforce_numeric_types(X_user, num_cols)
    for col in num_cols:
        X_user[col] = X_user[col].fillna(X_train[col].median())

    proba = best_model.predict_proba(X_user)[:, 1][0]
    risk_level = "HIGH RISK" if proba >= 0.5 else "LOW RISK"

    # SHAP Local (plot)
    X_user_transformed = prep.transform(X_user)
    shap_user = explainer.shap_values(X_user_transformed)[0]

    row_vec = (
        X_user_transformed[0].toarray().flatten()
        if hasattr(X_user_transformed[0], "toarray")
        else np.array(X_user_transformed[0]).flatten()
    )
    exp = shap.Explanation(
        values=shap_user,
        base_values=explainer.expected_value,
        data=row_vec,
        feature_names=feature_names,
    )
    plt.figure()
    shap.plots.waterfall(exp, show=False)
    local_fig = plt.gcf()
    plt.tight_layout()
    plt.close(local_fig)

    # SHAP Global (plot)
    plt.figure(figsize=(8, 5))
    shap.summary_plot(
        global_shap_values,
        X_test_transformed,
        feature_names=feature_names,
        plot_type="bar",
        max_display=10,
        show=False,
    )
    global_fig = plt.gcf()
    plt.tight_layout()
    plt.close(global_fig)

    # DiCE + highlighted table
    cf_df = None
    display_cf = pd.DataFrame()

    if role in ["Patient", "Clinician", "Engineer"]:
        try:
            cf = dice.generate_counterfactuals(
                query_instances=X_user,
                total_CFs=int(total_cfs),
                desired_class="opposite",
                features_to_vary=ACTIONABLE,
            )
            raw_cf_df = cf.cf_examples_list[0].final_cfs_df
            cf_df = raw_cf_df.copy()
            display_cf = highlight_changes(X_user, raw_cf_df)
        except:
            pass

    pred_md = generate_prediction_summary_md(risk_level, proba)
    local_md = generate_local_logic_md(role, shap_user, row_dict)
    global_md = generate_global_logic_md(role)
    cf_intro_md = generate_counterfactual_intro_md(risk_level)

    opt_cards = generate_action_plan_option_cards(
        role=role,
        cf_df=cf_df,
        current_inputs=row_dict,
        k=int(total_cfs),
    )

    return (
        pred_md,
        local_md,
        global_md,
        cf_intro_md,
        opt_cards[0],
        opt_cards[1],
        opt_cards[2],
        opt_cards[3],
        opt_cards[4],
        local_fig,
        global_fig,
        display_cf,
    )


# ============================================================
# 10) Load Patient
# ============================================================
def load_random_patient(split, type_filter):
    if split == "X_test":
        data_x, data_y = X_test, y_test
    else:
        data_x, data_y = X_train, y_train

    if type_filter == "Healthy":
        indices = data_y[data_y == 0].index
    elif type_filter == "Heart Disease":
        indices = data_y[data_y == 1].index
    else:
        indices = data_x.index

    selected_idx = (
        np.random.choice(indices) if len(indices) > 0 else data_x.sample(1).index[0]
    )

    row = data_x.loc[selected_idx]
    row_df = pd.DataFrame([row])
    row_df = impute_instance_row(row_df)
    row_df = enforce_numeric_types(row_df, num_cols)
    for col in num_cols:
        row_df[col] = row_df[col].fillna(X_train[col].median())

    return [row_df.iloc[0][col] for col in feature_cols]


# ============================================================
# 11) Role-based visibility (toggle whole sections)
# ============================================================
def update_visibility(role):
    show_local_section = role in ["Clinician", "Engineer"]
    show_global_section = role in ["Engineer", "Governance/Auditor"]
    show_cf_section = role in ["Patient", "Clinician", "Engineer"]
    show_perf_section = role in ["Engineer", "Governance/Auditor"]

    val_perf_plot = perf_fig if show_perf_section else None
    val_perf_report = perf_df if show_perf_section else None

    return (
        # reset prediction text
        gr.update(value=""),
        # reset local & global & cf text
        gr.update(value=""),
        gr.update(value=""),
        gr.update(value=""),
        # reset option cards
        gr.update(value=""),
        gr.update(value=""),
        gr.update(value=""),
        gr.update(value=""),
        gr.update(value=""),
        # reset plots & table
        gr.update(value=None),
        gr.update(value=None),
        gr.update(value=None),
        # toggle section containers
        gr.update(visible=show_local_section),
        gr.update(visible=show_global_section),
        gr.update(visible=show_cf_section),
        gr.update(visible=show_perf_section),
        # perf assets
        gr.update(value=val_perf_plot),
        gr.update(value=val_perf_report),
        # role focus & slider
        build_role_focus_box(role),
        gr.update(visible=show_cf_section),
    )


# ============================================================
# 12) UI Construction
# ============================================================
inputs_list = []
for col in feature_cols:
    if col in num_cols:
        inputs_list.append(gr.Number(label=col))
    else:
        vals = sorted([str(v) for v in X_train[col].dropna().unique().tolist()])
        if col in BOOL_LIKE_COLS:
            vals = ["False", "True"]
        if col in cat_unknown_cols and "unknown" not in vals:
            vals = ["unknown"] + vals
        inputs_list.append(gr.Dropdown(vals, label=col))

with gr.Blocks(title="Heart Disease AI Assistant") as demo:
    gr.Markdown("# Explainable AI in Healthcare: Heart Disease Prediction")
    gr.Markdown(
        "Select a stakeholder role to view the most relevant explanations for that perspective."
    )

    role = gr.Radio(
        ["Patient", "Clinician", "Governance/Auditor", "Engineer"],
        value="Clinician",
        label="Stakeholder Role",
    )

    role_question = gr.Markdown(build_role_focus_box("Clinician"))

    with gr.Accordion("Patient Data Input", open=True):
        gr.Markdown("### Patient Input Options")
        gr.Markdown(
            "Load a realistic example patient, or manually enter clinical values below."
        )

        with gr.Row():
            split_choice = gr.Dropdown(
                ["X_test", "X_train"], value="X_test", label="Dataset"
            )
            patient_type = gr.Radio(
                ["Any", "Healthy", "Heart Disease"], value="Any", label="Patient Status"
            )
            load_btn = gr.Button("Load Random Patient", variant="secondary")

        gr.Markdown("---")

        with gr.Row():
            cols = [gr.Column(), gr.Column(), gr.Column()]
            for i, inp in enumerate(inputs_list):
                with cols[i % 3]:
                    inp.render()

        total_cfs = gr.Slider(
            1,
            5,
            value=3,
            step=1,
            label="Counterfactual Options (2–5 recommended)",
            visible=True,
        )

    btn = gr.Button("Predict & Explain", variant="primary")

    gr.Markdown("## Results & Explanations")

    # Prediction
    gr.Markdown("### Prediction Summary")
    pred_md = gr.Markdown()

    # Local section container (spacing belongs here)
    with gr.Column(visible=True) as local_section:
        local_divider = gr.Markdown("---")
        local_header = gr.Markdown("### Local Explanation (Patient Level)")
        with gr.Row():
            with gr.Column(scale=1):
                local_md = gr.Markdown()
            with gr.Column(scale=1):
                local_plot = gr.Plot(label="Local Explanation (SHAP Waterfall)")
        gr.Markdown("<div style='height:14px;'></div>")

    # Global section container
    with gr.Column(visible=True) as global_section:
        global_divider = gr.Markdown("---")
        global_header = gr.Markdown("### Global Explanation (Population Level)")
        with gr.Row():
            with gr.Column(scale=1):
                global_md = gr.Markdown()
            with gr.Column(scale=1):
                global_plot = gr.Plot(label="Global Explanation (SHAP Global Bar)")
        gr.Markdown("<div style='height:14px;'></div>")

    # Counterfactual section container
    with gr.Column(visible=True) as cf_section:
        cf_divider = gr.Markdown("---")
        cf_header = gr.Markdown("### Counterfactual Explanations (Recourse)")

        cf_intro = gr.Markdown()
        gr.Markdown("<div style='height:10px;'></div>")

        with gr.Row():
            cf_opt1 = gr.Markdown()
            cf_opt2 = gr.Markdown()
            cf_opt3 = gr.Markdown()
            cf_opt4 = gr.Markdown()
            cf_opt5 = gr.Markdown()

        gr.Markdown("<div style='height:10px;'></div>")
        cf_table = gr.Dataframe(label="Counterfactual Actions ( '-' means unchanged )")

        gr.Markdown("<div style='height:14px;'></div>")

    # Performance section container
    with gr.Column(visible=False) as perf_section:
        perf_divider = gr.Markdown("---")
        gr.Markdown("### Model Performance Analysis")
        with gr.Row():
            perf_plot = gr.Plot(value=perf_fig, label="Confusion Matrix")
            perf_report = gr.Dataframe(value=perf_df, label="Classification Report")

    # Interactions
    load_btn.click(
        fn=load_random_patient, inputs=[split_choice, patient_type], outputs=inputs_list
    )

    btn.click(
        fn=predict_and_explain,
        inputs=[role, total_cfs] + inputs_list,
        outputs=[
            pred_md,
            local_md,
            global_md,
            cf_intro,
            cf_opt1,
            cf_opt2,
            cf_opt3,
            cf_opt4,
            cf_opt5,
            local_plot,
            global_plot,
            cf_table,
        ],
    )

    # Role change (toggle containers)
    role.change(
        fn=update_visibility,
        inputs=role,
        outputs=[
            pred_md,
            local_md,
            global_md,
            cf_intro,
            cf_opt1,
            cf_opt2,
            cf_opt3,
            cf_opt4,
            cf_opt5,
            local_plot,
            global_plot,
            cf_table,
            local_section,
            global_section,
            cf_section,
            perf_section,
            perf_plot,
            perf_report,
            role_question,
            total_cfs,
        ],
    )

    # Apply visibility once on startup
    demo.load(
        fn=update_visibility,
        inputs=role,
        outputs=[
            pred_md,
            local_md,
            global_md,
            cf_intro,
            cf_opt1,
            cf_opt2,
            cf_opt3,
            cf_opt4,
            cf_opt5,
            local_plot,
            global_plot,
            cf_table,
            local_section,
            global_section,
            cf_section,
            perf_section,
            perf_plot,
            perf_report,
            role_question,
            total_cfs,
        ],
    )

demo.launch(theme=gr.themes.Citrus())
