"""Materials-and-methods text and the reference list of the master report.

The methods section is generated from what the run actually did — the
evaluation protocol, the candidate pool, the statistics that were computed —
so it can be pasted into a manuscript with only light editing.  Every method
names its source; :class:`Citations` records which ones were cited and the
reference list at the end contains exactly those.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Mapping, Sequence

# key -> (in-text author string, year, full reference in APA 7 style)
REFERENCES: dict[str, tuple[str, str, str]] = {
    "apley2020": ("Apley & Zhu", "2020", "Apley, D. W., & Zhu, J. (2020). Visualizing the effects of predictor variables in black box supervised learning models. Journal of the Royal Statistical Society Series B: Statistical Methodology, 82(4), 1059–1086. https://doi.org/10.1111/rssb.12377"),
    "bergstra2012": ("Bergstra & Bengio", "2012", "Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. Journal of Machine Learning Research, 13, 281–305."),
    "bland1986": ("Bland & Altman", "1986", "Bland, J. M., & Altman, D. G. (1986). Statistical methods for assessing agreement between two methods of clinical measurement. The Lancet, 327(8476), 307–310. https://doi.org/10.1016/S0140-6736(86)90837-8"),
    "bouckaert2004": ("Bouckaert & Frank", "2004", "Bouckaert, R. R., & Frank, E. (2004). Evaluating the replicability of significance tests for comparing learning algorithms. In Advances in Knowledge Discovery and Data Mining (PAKDD 2004), Lecture Notes in Computer Science 3056 (pp. 3–12). Springer. https://doi.org/10.1007/978-3-540-24775-3_3"),
    "breiman2001": ("Breiman", "2001", "Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324"),
    "cawley2010": ("Cawley & Talbot", "2010", "Cawley, G. C., & Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. Journal of Machine Learning Research, 11, 2079–2107."),
    "chen2016": ("Chen & Guestrin", "2016", "Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (pp. 785–794). https://doi.org/10.1145/2939672.2939785"),
    "demsar2006": ("Demšar", "2006", "Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. Journal of Machine Learning Research, 7, 1–30."),
    "drucker1997": ("Drucker et al.", "1997", "Drucker, H., Burges, C. J. C., Kaufman, L., Smola, A., & Vapnik, V. (1997). Support vector regression machines. In Advances in Neural Information Processing Systems 9 (pp. 155–161). MIT Press."),
    "efron1993": ("Efron & Tibshirani", "1993", "Efron, B., & Tibshirani, R. J. (1993). An introduction to the bootstrap. Chapman & Hall."),
    "fisher2019": ("Fisher et al.", "2019", "Fisher, A., Rudin, C., & Dominici, F. (2019). All models are wrong, but many are useful: Learning a variable's importance by studying an entire class of prediction models simultaneously. Journal of Machine Learning Research, 20(177), 1–81."),
    "friedman1937": ("Friedman", "1937", "Friedman, M. (1937). The use of ranks to avoid the assumption of normality implicit in the analysis of variance. Journal of the American Statistical Association, 32(200), 675–701. https://doi.org/10.1080/01621459.1937.10503522"),
    "friedman2001": ("Friedman", "2001", "Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. The Annals of Statistics, 29(5), 1189–1232. https://doi.org/10.1214/aos/1013203451"),
    "geurts2006": ("Geurts et al.", "2006", "Geurts, P., Ernst, D., & Wehenkel, L. (2006). Extremely randomized trees. Machine Learning, 63(1), 3–42. https://doi.org/10.1007/s10994-006-6226-1"),
    "goldstein2015": ("Goldstein et al.", "2015", "Goldstein, A., Kapelner, A., Bleich, J., & Pitkin, E. (2015). Peeking inside the black box: Visualizing statistical learning with plots of individual conditional expectation. Journal of Computational and Graphical Statistics, 24(1), 44–65. https://doi.org/10.1080/10618600.2014.907095"),
    "gorishniy2021": ("Gorishniy et al.", "2021", "Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). Revisiting deep learning models for tabular data. In Advances in Neural Information Processing Systems 34 (pp. 18932–18943)."),
    "gorishniy2022": ("Gorishniy et al.", "2022", "Gorishniy, Y., Rubachev, I., & Babenko, A. (2022). On embeddings for numerical features in tabular deep learning. In Advances in Neural Information Processing Systems 35 (pp. 24991–25004)."),
    "gorishniy2025": ("Gorishniy et al.", "2025", "Gorishniy, Y., Kotelnikov, A., & Babenko, A. (2025). TabM: Advancing tabular deep learning with parameter-efficient ensembling. In International Conference on Learning Representations (ICLR 2025)."),
    "grinsztajn2022": ("Grinsztajn et al.", "2022", "Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? In Advances in Neural Information Processing Systems 35, Datasets and Benchmarks Track (pp. 507–520)."),
    "harris2020": ("Harris et al.", "2020", "Harris, C. R., Millman, K. J., van der Walt, S. J., et al. (2020). Array programming with NumPy. Nature, 585(7825), 357–362. https://doi.org/10.1038/s41586-020-2649-2"),
    "he2016": ("He et al.", "2016", "He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (pp. 770–778). https://doi.org/10.1109/CVPR.2016.90"),
    "hoerl1970": ("Hoerl & Kennard", "1970", "Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. Technometrics, 12(1), 55–67. https://doi.org/10.1080/00401706.1970.10488634"),
    "hollmann2025": ("Hollmann et al.", "2025", "Hollmann, N., Müller, S., Purucker, L., Krishnakumar, A., Körfer, M., Hoo, S. B., Schirrmeister, R. T., & Hutter, F. (2025). Accurate predictions on small data with a tabular foundation model. Nature, 637(8045), 319–326. https://doi.org/10.1038/s41586-024-08328-6"),
    "holm1979": ("Holm", "1979", "Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, 6(2), 65–70."),
    "holzmuller2024": ("Holzmüller et al.", "2024", "Holzmüller, D., Grinsztajn, L., & Steinwart, I. (2024). Better by default: Strong pre-tuned MLPs and boosted trees on tabular data. In Advances in Neural Information Processing Systems 37."),
    "huber1964": ("Huber", "1964", "Huber, P. J. (1964). Robust estimation of a location parameter. The Annals of Mathematical Statistics, 35(1), 73–101. https://doi.org/10.1214/aoms/1177703732"),
    "hunter2007": ("Hunter", "2007", "Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. Computing in Science & Engineering, 9(3), 90–95. https://doi.org/10.1109/MCSE.2007.55"),
    "hyndman2006": ("Hyndman & Koehler", "2006", "Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. International Journal of Forecasting, 22(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001"),
    "iman1980": ("Iman & Davenport", "1980", "Iman, R. L., & Davenport, J. M. (1980). Approximations of the critical region of the Friedman statistic. Communications in Statistics – Theory and Methods, 9(6), 571–595. https://doi.org/10.1080/03610928008827904"),
    "jamieson2016": ("Jamieson & Talwalkar", "2016", "Jamieson, K., & Talwalkar, A. (2016). Non-stochastic best arm identification and hyperparameter optimization. In Proceedings of the 19th International Conference on Artificial Intelligence and Statistics, PMLR 51 (pp. 240–248)."),
    "kaufman2024": ("Kaufman & Azencot", "2024", "Kaufman, I., & Azencot, O. (2024). First-order manifold data augmentation for regression learning. In Proceedings of the 41st International Conference on Machine Learning, PMLR 235."),
    "ke2017": ("Ke et al.", "2017", "Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. In Advances in Neural Information Processing Systems 30 (pp. 3146–3154)."),
    "kingma2015": ("Kingma & Ba", "2015", "Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. In International Conference on Learning Representations (ICLR 2015)."),
    "lakens2013": ("Lakens", "2013", "Lakens, D. (2013). Calculating and reporting effect sizes to facilitate cumulative science: A practical primer for t-tests and ANOVAs. Frontiers in Psychology, 4, 863. https://doi.org/10.3389/fpsyg.2013.00863"),
    "lecun1998": ("LeCun et al.", "1998", "LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. Proceedings of the IEEE, 86(11), 2278–2324. https://doi.org/10.1109/5.726791"),
    "lei2018": ("Lei et al.", "2018", "Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L. (2018). Distribution-free predictive inference for regression. Journal of the American Statistical Association, 113(523), 1094–1111. https://doi.org/10.1080/01621459.2017.1307116"),
    "li2018": ("Li et al.", "2018", "Li, L., Jamieson, K., DeSalvo, G., Rostamizadeh, A., & Talwalkar, A. (2018). Hyperband: A novel bandit-based approach to hyperparameter optimization. Journal of Machine Learning Research, 18(185), 1–52."),
    "lin1989": ("Lin", "1989", "Lin, L. I.-K. (1989). A concordance correlation coefficient to evaluate reproducibility. Biometrics, 45(1), 255–268. https://doi.org/10.2307/2532051"),
    "lundberg2017": ("Lundberg & Lee", "2017", "Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. In Advances in Neural Information Processing Systems 30 (pp. 4765–4774)."),
    "mckinney2010": ("McKinney", "2010", "McKinney, W. (2010). Data structures for statistical computing in Python. In Proceedings of the 9th Python in Science Conference (pp. 56–61). https://doi.org/10.25080/Majora-92bf1922-00a"),
    "nadeau2003": ("Nadeau & Bengio", "2003", "Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. Machine Learning, 52(3), 239–281. https://doi.org/10.1023/A:1024068626366"),
    "nemenyi1963": ("Nemenyi", "1963", "Nemenyi, P. B. (1963). Distribution-free multiple comparisons [Doctoral dissertation, Princeton University]."),
    "paszke2019": ("Paszke et al.", "2019", "Paszke, A., Gross, S., Massa, F., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. In Advances in Neural Information Processing Systems 32 (pp. 8024–8035)."),
    "pedregosa2011": ("Pedregosa et al.", "2011", "Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830."),
    "prechelt1998": ("Prechelt", "1998", "Prechelt, L. (1998). Early stopping — but when? In G. B. Orr & K.-R. Müller (Eds.), Neural Networks: Tricks of the Trade, Lecture Notes in Computer Science 1524 (pp. 55–69). Springer. https://doi.org/10.1007/3-540-49430-8_3"),
    "probst2019": ("Probst et al.", "2019", "Probst, P., Boulesteix, A.-L., & Bischl, B. (2019). Tunability: Importance of hyperparameters of machine learning algorithms. Journal of Machine Learning Research, 20(53), 1–32."),
    "prokhorenkova2018": ("Prokhorenkova et al.", "2018", "Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). CatBoost: Unbiased boosting with categorical features. In Advances in Neural Information Processing Systems 31 (pp. 6638–6648)."),
    "roberts2017": ("Roberts et al.", "2017", "Roberts, D. R., Bahn, V., Ciuti, S., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. Ecography, 40(8), 913–929. https://doi.org/10.1111/ecog.02881"),
    "shapiro1965": ("Shapiro & Wilk", "1965", "Shapiro, S. S., & Wilk, M. B. (1965). An analysis of variance test for normality (complete samples). Biometrika, 52(3–4), 591–611. https://doi.org/10.1093/biomet/52.3-4.591"),
    "shapley1953": ("Shapley", "1953", "Shapley, L. S. (1953). A value for n-person games. In H. W. Kuhn & A. W. Tucker (Eds.), Contributions to the Theory of Games II (pp. 307–317). Princeton University Press."),
    "strobl2008": ("Strobl et al.", "2008", "Strobl, C., Boulesteix, A.-L., Kneib, T., Augustin, T., & Zeileis, A. (2008). Conditional variable importance for random forests. BMC Bioinformatics, 9, 307. https://doi.org/10.1186/1471-2105-9-307"),
    "strumbelj2014": ("Štrumbelj & Kononenko", "2014", "Štrumbelj, E., & Kononenko, I. (2014). Explaining prediction models and individual predictions with feature contributions. Knowledge and Information Systems, 41(3), 647–665. https://doi.org/10.1007/s10115-013-0679-x"),
    "vanrijn2018": ("van Rijn & Hutter", "2018", "van Rijn, J. N., & Hutter, F. (2018). Hyperparameter importance across datasets. In Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining (pp. 2367–2376). https://doi.org/10.1145/3219819.3220058"),
    "varma2006": ("Varma & Simon", "2006", "Varma, S., & Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. BMC Bioinformatics, 7, 91. https://doi.org/10.1186/1471-2105-7-91"),
    "virtanen2020": ("Virtanen et al.", "2020", "Virtanen, P., Gommers, R., Oliphant, T. E., et al. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. Nature Methods, 17(3), 261–272. https://doi.org/10.1038/s41592-019-0686-2"),
    "wilcoxon1945": ("Wilcoxon", "1945", "Wilcoxon, F. (1945). Individual comparisons by ranking methods. Biometrics Bulletin, 1(6), 80–83. https://doi.org/10.2307/3001968"),
    "wold2001": ("Wold et al.", "2001", "Wold, S., Sjöström, M., & Eriksson, L. (2001). PLS-regression: A basic tool of chemometrics. Chemometrics and Intelligent Laboratory Systems, 58(2), 109–130. https://doi.org/10.1016/S0169-7439(01)00155-1"),
    "yao2022": ("Yao et al.", "2022", "Yao, H., Wang, Y., Zhang, L., Zou, J., & Finn, C. (2022). C-Mixup: Improving generalization in regression. In Advances in Neural Information Processing Systems 35 (pp. 3361–3376)."),
    "ye2025": ("Ye et al.", "2025", "Ye, H.-J., Yin, H.-H., Zhan, D.-C., & Chao, W.-L. (2025). Revisiting nearest neighbor for tabular data: A deep tabular baseline two decades later. In International Conference on Learning Representations (ICLR 2025)."),
}

MODEL_REFERENCES: dict[str, tuple[str, ...]] = {
    "ridge": ("hoerl1970",),
    "pls": ("wold2001",),
    "svr_rbf": ("drucker1997",),
    "random_forest": ("breiman2001",),
    "extra_trees": ("geurts2006",),
    "xgboost": ("chen2016",),
    "lightgbm": ("ke2017",),
    "catboost": ("prokhorenkova2018",),
    "tabpfn": ("hollmann2025",),
    "residual_mlp": ("he2016",),
    "resnet1d": ("he2016",),
    "cnn1d": ("lecun1998",),
    "mlp_embeddings": ("gorishniy2022",),
    "ft_transformer": ("gorishniy2021",),
    "modern_nca": ("ye2025",),
    "tabm": ("gorishniy2025",),
    "realmlp": ("holzmuller2024",),
}

NEURAL_MODELS = {
    "deep_mlp", "wide_mlp", "residual_mlp", "multi_branch_mlp", "bottleneck_mlp", "cnn1d", "resnet1d",
    "grouped_fusion", "mlp_embeddings", "ft_transformer", "modern_nca", "tabm", "realmlp",
}

AUGMENTATION_TEXT: dict[str, tuple[str, tuple[str, ...]]] = {
    "c_mixup": ("C-Mixup, which mixes pairs of training rows with a probability that decreases with the distance between their targets", ("yao2022",)),
    "foma": ("first-order manifold augmentation (FOMA), which perturbs training rows along the leading singular directions of a batch", ("kaufman2024",)),
    "calibrated_noise": ("calibrated Gaussian input noise scaled to each input's standard deviation", ()),
    "spectral_perturbation": ("smooth spectral perturbation of ordered (spectrum-like) inputs", ()),
    "feature_masking": ("stochastic feature masking", ()),
}

LOSS_TEXT = {
    "mse": "mean squared error",
    "huber": "Huber loss",
    "mae": "mean absolute error",
    "log_cosh": "log-cosh loss",
}


class Citations:
    """Collects the references cited in the report, in a stable order."""

    def __init__(self) -> None:
        self.used: list[str] = []

    def _use(self, key: str) -> tuple[str, str]:
        if key not in REFERENCES:
            raise KeyError(key)
        if key not in self.used:
            self.used.append(key)
        authors, year, _full = REFERENCES[key]
        return authors, year

    def cite(self, *keys: str) -> str:
        """Parenthetical: (Nadeau & Bengio, 2003; Holm, 1979)."""

        parts = []
        for key in keys:
            authors, year = self._use(key)
            parts.append(f"{authors}, {year}")
        return f"({'; '.join(parts)})" if parts else ""

    def narrative(self, key: str) -> str:
        """Narrative: Nadeau and Bengio (2003)."""

        authors, year = self._use(key)
        return f"{authors.replace(' & ', ' and ')} ({year})"

    def entries(self) -> list[str]:
        return sorted((REFERENCES[key][2] for key in self.used), key=lambda text: text.casefold())


def augmentation_components(augmentation_id: str) -> list[str]:
    tokens = re.split(r"[^a-z0-9_]+", augmentation_id.lower())
    return [token for token in tokens if token in AUGMENTATION_TEXT]


@dataclass
class MethodsContext:
    config: Any
    n_experiments: int
    n_tasks: int
    rows_per_experiment: Sequence[int]
    grouped: bool
    n_groups: int | None
    models: Sequence[tuple[str, str]]               # (model_id, display name) actually evaluated
    augmentations: Sequence[str]
    scalers: Sequence[str]
    losses: Sequence[str]
    has_confirmation: bool
    has_external: bool
    holdout: bool
    explanation_settings: Any = None
    digging: Any = None
    factor_analysis: bool = False
    packages: Mapping[str, str] = field(default_factory=dict)
    python_version: str = ""
    friedman_used: bool = False
    seeds: Sequence[int] = ()


def _join(items: Sequence[str]) -> str:
    items = [item for item in items if item]
    if len(items) <= 1:
        return "".join(items)
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def write_methods(doc: Any, context: MethodsContext, cites: Citations) -> None:
    config = context.config
    doc.h2("Materials and methods")
    doc.note(
        "This section is generated from the settings and outputs of this run. Edit freely for a manuscript; "
        "every number below is reproducible from the files listed in the appendix."
    )

    # ---------------------------------------------------------------- data
    doc.h3("Data")
    rows = list(context.rows_per_experiment)
    row_text = (
        f"{min(rows)}–{max(rows)} complete observations per experiment" if rows and min(rows) != max(rows)
        else f"{rows[0]} complete observations" if rows else "the available observations"
    )
    paragraph = (
        f"Each experiment is one combination of input (predictor) and output (response) columns; the run comprised "
        f"{context.n_experiments} experiment(s) grouped into {context.n_tasks} Target Task(s), where a Target Task is the "
        f"set of experiments that predict the same outputs and are therefore ranked against each other. "
        f"Rows with a missing value in any selected column were removed per experiment (listwise deletion), leaving {row_text}."
    )
    if context.grouped:
        paragraph += (
            f" Observations were nested in {context.n_groups or 'several'} groups (a Group ID such as a sampling day or tank). "
            "Every resampling step kept all rows of a group in the same fold, so the reported errors measure prediction for "
            f"new groups rather than new rows of known groups {cites.cite('roberts2017')}."
        )
    else:
        paragraph += (
            " No Group ID was supplied, so rows were treated as independent; if several rows share a source (day, tank, "
            f"subject), the errors below are optimistic {cites.cite('roberts2017')}."
        )
    doc.p(paragraph)

    # -------------------------------------------------------- preprocessing
    doc.h3("Preprocessing and data augmentation")
    scalers = _join([f"{scaler}" for scaler in context.scalers]) or "standard"
    doc.p(
        f"Inputs and outputs were scaled ({scalers} scaling) with parameters estimated on the training rows of each split "
        "only; predictions were transformed back to the original units before any metric was computed, so no information "
        "from test rows entered preprocessing."
    )
    methods = []
    for augmentation in context.augmentations:
        for component in augmentation_components(augmentation):
            text, keys = AUGMENTATION_TEXT[component]
            entry = f"{text} {cites.cite(*keys)}".strip()
            if entry not in methods:
                methods.append(entry)
    if methods:
        doc.p(
            f"Training data were optionally enlarged with {_join(methods)}. Synthetic rows were generated from the training "
            f"rows of each split only (ratio {config.augmentation_ratio:g} of the training size, "
            f"{config.augmentation_repeats} repeat(s)); test rows were never augmented. "
            + (
                "The selected methods were applied jointly to the training data."
                if config.augmentation_policy == "combined" and context.digging is None
                else "Each augmentation was evaluated as a separate configuration against the original data on identical splits."
            )
        )

    # --------------------------------------------------------------- models
    doc.h3("Candidate models")
    entries = []
    for model_id, name in context.models:
        keys = MODEL_REFERENCES.get(model_id, ())
        if model_id == "mean":
            entries.append("a mean (dummy) predictor as the no-skill baseline")
        else:
            entries.append(f"{name} {cites.cite(*keys)}".strip())
    neural = any(model_id in NEURAL_MODELS for model_id, _ in context.models)
    doc.p(
        f"The candidate pool comprised {_join(entries)}. Classical models were implemented with scikit-learn "
        f"{cites.cite('pedregosa2011')}"
        + (f" and neural networks with PyTorch {cites.cite('paszke2019')}." if neural else ".")
    )
    if any(model_id in NEURAL_MODELS for model_id, _ in context.models):
        losses = _join([LOSS_TEXT.get(loss, loss) for loss in context.losses])
        huber = f" {cites.cite('huber1964')}" if "huber" in context.losses else ""
        doc.p(
            f"Neural networks were trained with the Adam/AdamW optimizer {cites.cite('kingma2015')} for at most "
            f"{config.epochs} epochs with batch size {config.batch_size} and learning rate {config.learning_rate:g}. "
            f"Early stopping {cites.cite('prechelt1998')} monitored the error on a validation subset of "
            f"{config.validation_ratio:.0%} of each training split and stopped after "
            + (
                f"a patience chosen from {_join([str(v) for v in context.digging.plan.patience_grid])} epochs (searched in "
                "stage 3 of Auto Digging) "
                if context.digging is not None
                else f"{config.patience} epochs "
            )
            + f"without improvement, restoring the best weights. Loss functions compared: {losses}{huber}."
        )

    # ------------------------------------------------------- evaluation design
    doc.h3("Evaluation protocol")
    if context.holdout:
        doc.p(
            f"Models were evaluated on a single held-out test split of {config.test_size:.0%} of the observations"
            + (" (the most recent rows, chronological split)" if config.holdout_chronological else "")
            + ". All configurations used the same split, so their test errors are paired."
        )
    elif context.digging is not None:
        plan = context.digging.plan
        doc.p(
            "The search stages are described under Automated configuration search. The ranking tables and figures of this "
            f"report come from its final comparison: {plan.folds}-fold cross-validation repeated {plan.final_repeats} times, "
            f"each repetition on a new random partition (seed {plan.random_seed} + 7919 + repetition − 1) that was not used "
            "while searching. All finalists of a Target Task and the Mean baseline saw identical partitions, so their fold "
            "errors are paired and can be compared fold by fold."
        )
    else:
        repeats = config.repetitions
        doc.p(
            f"In the screening stage every configuration was evaluated by {config.screening_folds}-fold cross-validation"
            + (f" repeated {repeats} times; each repetition used a new random partition (seed {config.random_seed} + "
               "repetition − 1)" if repeats > 1 else "")
            + ". All configurations of a Target Task saw identical partitions, so their fold errors are paired and can be "
            "compared fold by fold."
        )
    if context.has_confirmation:
        doc.p(
            f"The top configurations of each Target Task were promoted to a confirmation stage of repeated nested "
            f"cross-validation {cites.cite('varma2006', 'cawley2010')}: {config.confirmation_repeats} repeat(s) of "
            f"{config.confirmation_folds}-fold outer cross-validation, inside each outer training set a "
            f"{config.confirmation_inner_folds}-fold inner cross-validation selected hyperparameters by random search over "
            f"a predefined grid (at most {config.confirmation_tuning_budget} candidates) {cites.cite('bergstra2012')}. "
            "The outer test folds were used only to score the configuration chosen inside, so the confirmation estimate is "
            "free of the optimistic selection bias that affects the screening leader."
        )
    elif context.digging is None:
        doc.p(
            "No confirmation stage was run. The screening leader was selected on the same folds that score it, so its "
            f"estimate is optimistically biased (the winner's curse) {cites.cite('cawley2010')}; differences between "
            "statistically tied configurations should not be over-interpreted."
        )
    if context.has_external:
        doc.p(
            "The development-selected configuration was then frozen, refit on all development rows and evaluated once on an "
            "independent external dataset whose targets were not used in any earlier step."
        )

    # ----------------------------------------------------------------- metrics
    doc.h3("Performance metrics")
    doc.p(
        "For each output, the mean absolute error (MAE), root mean squared error (RMSE), the coefficient of determination "
        "(R²) and the mean absolute percentage error (MAPE) were computed on out-of-fold predictions. The normalised MAE "
        "(NMAE) divides MAE by the mean absolute value of the observed output, making outputs in different units "
        "comparable; the macro NMAE averages NMAE over outputs. The ranking statistic is the mean of the per-fold macro "
        "NMAE over all fold evaluations, so the ranking, its confidence interval and the paired tests use the same numbers. "
        f"MAPE is reported for intuition only and never used for selection, because it is unstable near zero {cites.cite('hyndman2006')}."
    )

    # -------------------------------------------------------------- statistics
    doc.h3("Statistical analysis")
    doc.p(
        "Fold evaluations of repeated cross-validation are not independent, because training sets overlap; the naive "
        "standard error of their mean is therefore too small. Confidence intervals of the mean fold NMAE use the "
        f"corrected resampled t statistic of {cites.narrative('nadeau2003')}, which inflates the variance by "
        "(1/J + n_test/n_train) for J fold evaluations, with J − 1 degrees of freedom; this correction keeps the type I "
        f"error close to nominal {cites.cite('bouckaert2004')}."
    )
    doc.p(
        "Within each Target Task, every configuration was compared with the leader by the same corrected resampled t-test "
        "applied to the paired per-fold differences, and the p-values of these comparisons were adjusted with Holm's step-down "
        f"procedure {cites.cite('holm1979')}. Configurations whose adjusted p-value was at least 0.05 are reported as "
        "'not significantly worse than the leader' (statistically tied). The leader was compared with the Mean baseline as a "
        "single pre-planned, unadjusted test. The Wilcoxon signed-rank test on the same differences "
        f"{cites.cite('wilcoxon1945')} is reported as a distribution-free sensitivity check. When only one test split exists "
        "(holdout), configurations were compared on the per-observation errors of the shared test rows with the Wilcoxon "
        f"test and a percentile bootstrap confidence interval {cites.cite('efron1993')}."
    )
    if context.friedman_used:
        doc.p(
            f"For a joint view of the top configurations, the Friedman test {cites.cite('friedman1937')} with the "
            f"Iman–Davenport F approximation {cites.cite('iman1980')} was applied with fold evaluations as blocks; Kendall's "
            f"W summarises the agreement of the rankings, and the Nemenyi critical difference {cites.cite('nemenyi1963')} is "
            f"drawn in critical-difference diagrams {cites.cite('demsar2006')}. Because the blocks come from one dataset and "
            "share training rows, these rank statistics are descriptive; the corrected t-tests above are the inferential basis."
        )
    if context.factor_analysis:
        doc.p(
            "To estimate how much each configuration choice matters, a main-effects analysis of variance (Type II sums of "
            "squares) was fitted to log NMAE of every screening fold evaluation, with model architecture, input set, "
            "augmentation, loss and scaler as factors and the fold (Target Task × repetition × fold) as a blocking factor. "
            f"Effect sizes are partial η² {cites.cite('lakens2013')}; because fold evaluations are correlated, the ANOVA "
            "p-values are approximate and the effect sizes are the quantity of interest, in the spirit of hyperparameter "
            f"importance studies {cites.cite('probst2019', 'vanrijn2018')}. Matched effects compare each level of a factor "
            "with its reference level (original data, MSE loss, standard scaling) within otherwise identical configurations "
            "and folds; the median relative change in NMAE is reported with a percentile bootstrap 95% CI (2,000 resamples), "
            "a Wilcoxon signed-rank test and Holm adjustment across the levels of each factor."
        )
    doc.p(
        "Agreement between out-of-fold predictions and observations of the leading configuration is shown with R², Lin's "
        f"concordance correlation coefficient {cites.cite('lin1989')}, Bland–Altman bias and 95% limits of agreement "
        f"{cites.cite('bland1986')}, and normal Q–Q plots of residuals with the Shapiro–Wilk test {cites.cite('shapiro1965')}. "
        "With repeated cross-validation, the predictions of an observation were averaged over repetitions before plotting. "
        "All tests are two-sided with α = 0.05 unless stated otherwise."
    )

    # --------------------------------------------------------------------- XAI
    settings = context.explanation_settings
    if settings is not None:
        doc.h3("Explainability analysis")
        doc.p(
            f"The input contributions of the selected configuration were analysed on {settings.folds}-fold cross-validation "
            "splits, refitting the full pipeline (scaling, augmentation, model) in each fold, so every importance refers to "
            "held-out data. Permutation feature importance (PFI) is the increase in held-out NMAE when one input is shuffled "
            f"in the test fold ({settings.permutation_repeats} shuffles per fold) {cites.cite('breiman2001', 'fisher2019')}. "
            "Because permuting one of several correlated inputs understates their shared contribution and evaluates the model "
            f"off the data distribution {cites.cite('strobl2008')}, inputs were clustered by |Spearman ρ| ≥ "
            f"{settings.correlation_threshold:g} (average linkage) and each cluster was also permuted jointly. Drop-column "
            f"importance (leave-one-covariate-out, LOCO) {cites.cite('lei2018')} retrains the model without the input and "
            "compares held-out NMAE on identical folds; it directly answers whether an input can be removed. PFI and LOCO "
            "use the corrected resampled t-test (one-sided, H1: importance > 0) with Holm adjustment across inputs."
        )
        doc.p(
            f"SHAP values {cites.cite('lundberg2017', 'shapley1953')} were estimated with antithetic permutation sampling "
            f"{cites.cite('strumbelj2014')} ({settings.shap_orderings} orderings) against a background of "
            f"{settings.shap_background} training rows of the same fold, for up to {settings.shap_max_rows} test rows; the "
            "values of each row sum exactly to its prediction minus the mean background prediction. The shape of each effect "
            f"is shown with accumulated local effects (ALE) {cites.cite('apley2020')}, which remain valid for correlated "
            f"inputs, together with partial dependence {cites.cite('friedman2001')} and individual conditional expectation "
            f"curves {cites.cite('goldstein2015')}, computed on a model fitted to all rows."
        )
        doc.p(
            "Each input received a verdict: 'Keep' when removing it (LOCO) or shuffling it (PFI) significantly increased the "
            "held-out error after Holm adjustment; 'Redundant' when it belongs to a correlated cluster whose joint "
            "permutation matters (one member suffices); 'Keep (weak evidence)' for an unadjusted p < 0.05 only; otherwise "
            "'Candidate for removal'. When a reduced input set was proposed, it was re-evaluated on fresh partitions and "
            "compared with the full set by the paired corrected t-test."
        )

    # ------------------------------------------------------------ Auto Digging
    digging = context.digging
    if digging is not None:
        plan = digging.plan
        doc.h3("Automated configuration search (Auto Digging)")
        doc.p(
            "Configuration choices were searched in stages ordered by their expected influence on the error: model "
            "architecture first, then data augmentation, early-stopping patience, input/output scaling and loss, and finally "
            "model hyperparameters. The order follows evidence that the model family dominates performance on tabular data "
            f"{cites.cite('grinsztajn2022')} and that a few hyperparameters account for most of the tunability of each "
            f"algorithm {cites.cite('probst2019', 'vanrijn2018')}. After the architecture screen, the configurations "
            "statistically indistinguishable from the leader (corrected resampled t-test, Holm adjustment) advanced — at "
            f"least two and at most {plan.keep_after_architecture}, with no more than two input sets per model family; "
            f"after the augmentation stage the field was narrowed to the best {plan.keep_after_refinement} by mean fold "
            f"NMAE. This follows the logic of successive halving {cites.cite('jamieson2016', 'li2018')}: later, more "
            "detailed stages spend their budget only on competitive candidates."
        )
        doc.p(
            f"The plan used {plan.folds}-fold cross-validation with {plan.screen_repeats} repetition(s) for the architecture "
            f"screen, {plan.refine_repeats} for refinement stages and {plan.final_repeats} for the final comparison; up to "
            f"{plan.keep_after_architecture} architectures advanced, {plan.keep_after_refinement} after refinement, and "
            f"{plan.final_candidates} reached the final comparison. Hyperparameters were searched by random search "
            f"{cites.cite('bergstra2012')} with {plan.coarse_trials} coarse trials over the full range followed by "
            f"{plan.fine_trials} trials around the best value. A change was adopted only if it lowered mean fold NMAE by "
            "at least 1% (parsimony rule). The final comparison used new random partitions (seed "
            f"{plan.random_seed} + 7919) that played no part in the search, together with the Mean baseline; this reduces "
            "— but, unlike nested cross-validation, does not fully remove — the optimism of the selected configuration "
            f"{cites.cite('cawley2010')}."
            + (
                " The finalists and the baseline were then re-scored by repeated nested cross-validation with fresh "
                "partitions, and the recommended configuration is the leader of that confirmation ranking."
                if plan.run_nested_confirmation and context.has_confirmation
                else " The recommended configuration is the leader of the final comparison, excluding the baseline."
            )
            + " The recommended configuration and the next ones (up to three per Target Task, Reported R² > 0) were "
            "refit on all rows and saved for deployment."
        )

    # -------------------------------------------------------------- software
    doc.h3("Software and reproducibility")
    packages = ", ".join(f"{name} {version}" for name, version in context.packages.items() if version != "not installed")
    doc.p(
        f"Analyses were run in Python {context.python_version} with {packages}. Numerical work used NumPy "
        f"{cites.cite('harris2020')}, SciPy {cites.cite('virtanen2020')} and pandas {cites.cite('mckinney2010')}; figures "
        f"were drawn with Matplotlib {cites.cite('hunter2007')}. The random seed was {config.random_seed}; the complete "
        "configuration, package versions and an inventory of every output file are stored in run_manifest.json."
    )


def write_references(doc: Any, cites: Citations) -> None:
    doc.h2("References")
    for entry in cites.entries():
        doc.p(entry)
