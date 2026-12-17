const names = {
  eyelid: "Eyelid",
  nail: "Fingernail",
  fusion: "Matched fusion",
};
const colors = { eyelid: "#80334e", nail: "#18726d", fusion: "#645284" };
const pct = (x) => (100 * x).toFixed(2) + "%";
function curve(groups, key, title, xlabel, ylabel) {
  const lines = Object.entries(groups)
    .map(([s, g]) => {
      const path = g[key]
        .map(
          ([x, y], i) =>
            (i ? "L" : "M") +
            (40 + 245 * x).toFixed(2) +
            " " +
            (155 - 135 * y).toFixed(2),
        )
        .join(" ");
      return (
        '<path d="' +
        path +
        '" fill="none" stroke="' +
        colors[s] +
        '" stroke-width="2"/>'
      );
    })
    .join("");
  return (
    '<figure><svg viewBox="0 0 305 195" class="chartframe" role="img" aria-label="' +
    title +
    '"><title>' +
    title +
    '</title><path d="M40 20V155H285" stroke="#777" fill="none"/><g font-size="11" fill="#554b50"><text x="26" y="158">0</text><text x="26" y="26">1</text><text x="280" y="170">1</text><text x="155" y="187" text-anchor="middle">' +
    xlabel +
    '</text><text transform="translate(16,95) rotate(-90)" text-anchor="middle">' +
    ylabel +
    "</text></g>" +
    lines +
    "</svg><figcaption>" +
    title +
    "</figcaption></figure>"
  );
}
export function renderEvaluation(container, groups) {
  const sites = Object.keys(names);
  const fields = [
    ["n", "Participants"],
    ["n_anemia", "With anemia"],
    ["n_non_anemia", "Without anemia"],
    ["accuracy", "Accuracy"],
    ["sensitivity", "Sensitivity"],
    ["specificity", "Specificity"],
    ["precision", "Precision"],
    ["f1", "F1-score"],
    ["auroc", "AUROC"],
    ["average_precision", "Average precision"],
  ];
  const row = (label, values) =>
    '<tr><th scope="row">' +
    label +
    "</th>" +
    values.map((v) => "<td>" + v + "</td>").join("") +
    "</tr>";
  const rows = fields.map(([k, n], i) =>
    row(
      n,
      sites.map((s) => {
        const v = groups[s].metrics[k];
        return i < 3 ? v : i < 7 ? pct(v) : v.toFixed(4);
      }),
    ),
  );
  rows.push(
    row(
      "95% bootstrap sensitivity interval",
      sites.map((s) => groups[s].sensitivity_ci.map(pct).join(" – ")),
    ),
  );
  rows.push(
    row(
      "Matrix [[TN, FP], [FN, TP]]",
      sites.map((s) => {
        const m = groups[s].metrics;
        return "[[" + m.tn + ", " + m.fp + "], [" + m.fn + ", " + m.tp + "]]";
      }),
    ),
  );
  rows.push(
    row("Cutoff policy", [
      "Fixed 0.5",
      "Original85",
      "Joint accuracy–sensitivity",
    ]),
  );
  rows.push(
    row(
      "Cutoffs by held-out fold",
      sites.map((s) => groups[s].cutoffs.map((c) => c.toFixed(4)).join(", ")),
    ),
  );
  container.innerHTML =
    '<p>Historical five-fold internal evaluation. Each participant contributed one held-out score per pathway. The matched analysis used seed 20261029. Today’s individual results use separate demonstration fits.</p><div class="table-wrap"><table><thead><tr><th>Measure</th>' +
    sites
      .map((s) => '<th style="color:' + colors[s] + '">' + names[s] + "</th>")
      .join("") +
    "</tr></thead><tbody>" +
    rows.join("") +
    '</tbody></table></div><p>The eyelid study included five more participants than the paired comparison. On the matched folds under the same joint policy, the eyelid and nail controls detected 9 and 12 of 19 cases, respectively. The fixed geometric candidate detected 17 at the primary seed and 15 and 14 at the other two. The broader nested search did not establish a general fusion advantage.</p><div class="guides">' +
    curve(groups, "roc", "ROC curve", "False-positive rate", "Sensitivity") +
    curve(groups, "pr", "Precision–recall curve", "Recall", "Precision") +
    "</div><p>" +
    sites
      .map((s) => '<b style="color:' + colors[s] + '">━ ' + names[s] + "</b>")
      .join("　") +
    "</p><p><b>Image degradation.</b> High Gaussian noise reduced mean eyelid sensitivity from 73.68% to 56.14%. High blur reduced nail detections from 11/19 to 3/19 (paired 95% interval for change −63.16 to −21.05 percentage points). With both sites blurred, primary-seed fusion detected 12/19.</p><small>Sources: E4 candidate predictions, N_AUG A0/S2 Original85, FUSION_OPTIMIZATION raw geometric joint50 and REPRESENTATIVE_ROBUSTNESS clean replay. No independent external evaluation.</small>";
}
