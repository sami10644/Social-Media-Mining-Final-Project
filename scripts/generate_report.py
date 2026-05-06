"""
Generate a PDF report summarizing the FoS link prediction research.
"""

from fpdf import FPDF
import os
from fos_project.paths import PLOTS_DIR, RESULTS_DIR, ensure_results_dirs

PLOTS = str(PLOTS_DIR)
OUT = str(RESULTS_DIR)

ensure_results_dirs()


class Report(FPDF):
    def header(self):
        if self.page_no() > 1:
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(120, 120, 120)
            self.cell(0, 8, "FoS Link Prediction: Predicting Emerging Interdisciplinary Fields", align="C")
            self.ln(4)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}}", align="C")

    def section_title(self, title):
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(30, 60, 120)
        self.ln(4)
        self.cell(0, 10, title)
        self.ln(8)

    def subsection_title(self, title):
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(50, 50, 50)
        self.ln(2)
        self.cell(0, 8, title)
        self.ln(6)

    def body_text(self, text):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(30, 30, 30)
        self.multi_cell(0, 5.5, text)
        self.ln(2)

    def add_figure(self, path, caption="", w=180):
        if os.path.exists(path):
            x = (210 - w) / 2
            self.image(path, x=x, w=w)
            if caption:
                self.set_font("Helvetica", "I", 8)
                self.set_text_color(80, 80, 80)
                self.cell(0, 5, caption, align="C")
                self.ln(6)

    def table_header(self, cols, widths):
        self.set_font("Helvetica", "B", 9)
        self.set_fill_color(30, 60, 120)
        self.set_text_color(255, 255, 255)
        for col, w in zip(cols, widths):
            self.cell(w, 7, col, border=1, align="C", fill=True)
        self.ln()

    def table_row(self, cols, widths, highlight=False):
        self.set_font("Helvetica", "", 9)
        if highlight:
            self.set_fill_color(230, 240, 255)
            self.set_text_color(30, 30, 30)
        else:
            self.set_fill_color(255, 255, 255)
            self.set_text_color(50, 50, 50)
        for col, w in zip(cols, widths):
            self.cell(w, 6, col, border=1, align="C", fill=highlight)
        self.ln()


pdf = Report()
pdf.alias_nb_pages()
pdf.set_auto_page_break(auto=True, margin=20)

# ═══════════════════════════════════════════════════
# TITLE PAGE
# ═══════════════════════════════════════════════════
pdf.add_page()
pdf.ln(50)
pdf.set_font("Helvetica", "B", 24)
pdf.set_text_color(30, 60, 120)
pdf.cell(0, 12, "Predicting Emerging Interdisciplinary", align="C")
pdf.ln(14)
pdf.cell(0, 12, "Fields of Study", align="C")
pdf.ln(20)

pdf.set_font("Helvetica", "", 13)
pdf.set_text_color(60, 60, 60)
pdf.cell(0, 8, "A Vector Space and Graph Feature Approach", align="C")
pdf.ln(8)
pdf.cell(0, 8, "to Link Prediction on the OpenAlex FoS Dataset", align="C")
pdf.ln(30)

pdf.set_font("Helvetica", "", 11)
pdf.set_text_color(80, 80, 80)
pdf.cell(0, 7, "Abdullah As Sami, Vishnu Pujari, Mohaimin Rafi, Tahsun Rahman Khan", align="C")
pdf.ln(12)
pdf.cell(0, 7, "April 2026", align="C")

# ═══════════════════════════════════════════════════
# 1. INTRODUCTION
# ═══════════════════════════════════════════════════
pdf.add_page()
pdf.section_title("1. Introduction")

pdf.body_text(
    "Academic research is increasingly interdisciplinary. Fields that once operated "
    "in isolation now regularly intersect, producing new areas of inquiry at their "
    "boundaries. Understanding where these intersections will emerge next is valuable "
    "for researchers looking to position themselves at knowledge frontiers, for funding "
    "agencies allocating resources, and for universities planning curriculum development."
)

pdf.body_text(
    "This project addresses the problem of link prediction on a temporal graph of "
    "academic fields. Using the OpenAlex Fields of Study (FoS) dataset, which tracks "
    "co-occurrence patterns between academic concepts across 24 years of publication "
    "data, we aim to predict which pairs of fields will produce joint publications "
    "for the first time in future years. The core question is straightforward: given "
    "the history of how fields have connected through shared papers, can we identify "
    "which currently unconnected fields are likely to converge?"
)

pdf.body_text(
    "The original FoS dataset paper approaches this problem using Graph Neural Networks "
    "(GNNs), which require substantial computational resources and training. Our approach "
    "takes a different direction. We explore whether carefully engineered graph features "
    "and modified vector embeddings can achieve competitive prediction accuracy without "
    "any deep learning. This makes the approach simpler, faster, fully interpretable, "
    "and reproducible on any standard computer."
)

# ═══════════════════════════════════════════════════
# 2. DATASET
# ═══════════════════════════════════════════════════
pdf.section_title("2. Dataset Description")

pdf.body_text(
    "The dataset centers on two broad academic domains, Art and Business, and contains "
    "3,238 academic concepts organized in a hierarchy. At the top level (level 0) sit "
    "Art and Business themselves. Below them are 19 level-1 fields such as Marketing, "
    "Finance, Literature, and Visual Arts. These branch further into 1,604 level-2 "
    "subfields, 1,046 level-3 topics, and 567 additional niche concepts at levels 4 "
    "and 5. The distribution is concentrated at levels 2 and 3, where most of the "
    "specific research areas live."
)

pdf.add_figure(f"{PLOTS}/1_node_hierarchy.png", "Figure 1: Distribution of nodes across hierarchy levels.", w=120)

pdf.body_text(
    "For each year from 2002 to 2025, the dataset records which pairs of concepts "
    "appeared together in published papers and how many papers contained that pairing. "
    "Across all 24 years, there are 596,283 unique pairs. The graph grows steadily "
    "over time: roughly 94,000 pairs were active in 2002, growing to over 166,000 "
    "by 2021. Each year, approximately 10,000 to 40,000 new pairs appear that were "
    "never seen before, representing genuinely new interdisciplinary connections."
)

pdf.add_figure(f"{PLOTS}/2_temporal_growth.png", "Figure 2: Temporal growth patterns of the FoS co-occurrence graph.", w=170)

pdf.body_text(
    "Each node also comes with a 768-dimensional semantic embedding generated by the "
    "ALAN model using the concept's name, description, and hierarchical position. These "
    "embeddings place semantically similar concepts near each other in vector space. "
    "However, an important observation is that these embeddings are quite uniform: the "
    "average pairwise cosine similarity between random nodes is 0.88, with a standard "
    "deviation of only 0.045. This means most concepts are already very close to each "
    "other in embedding space, which limits the discriminative power of semantic "
    "similarity alone."
)

# ═══════════════════════════════════════════════════
# 3. METHODOLOGY
# ═══════════════════════════════════════════════════
pdf.add_page()
pdf.section_title("3. Methodology")

pdf.subsection_title("3.1 Problem Formulation")

pdf.body_text(
    "We frame this as a binary classification task. Given the graph state up to year T, "
    "for any pair of nodes (A, B) that has never co-occurred, we want to predict whether "
    "it will appear in subsequent years. We split the data temporally: years 2002 to 2015 "
    "serve as the training period (426,310 observed edges), 2016 to 2020 as validation "
    "(72,138 new edges), and 2021 to 2025 as the final test set (97,835 new edges). "
    "Negative samples are drawn by randomly selecting pairs that never appear in any year."
)

pdf.subsection_title("3.2 Feature Engineering")

pdf.body_text(
    "The central contribution of this work is a set of 22 hand-crafted features computed "
    "for each candidate pair. These features fall into four categories that capture "
    "different aspects of why two fields might start co-occurring."
)

pdf.body_text(
    "The first category is pair history features. For a given pair, we look at their "
    "publication count in the previous year, the sum over the last three and five years, "
    "the momentum (whether counts are trending upward), the volatility (standard deviation "
    "of counts), the time since last activity, and whether the pair was ever observed. "
    "Interestingly, for the task of predicting entirely new edges, these features carry "
    "no signal because by definition the pairs have zero history. This was a useful "
    "negative finding."
)

pdf.body_text(
    "The second category is structural features, and this is where the strongest predictive "
    "signal lives. We compute the number of common neighbors between two nodes (if Marketing "
    "connects to both AI and Healthcare, then AI and Healthcare share Marketing as a common "
    "neighbor), the Jaccard coefficient (common neighbors divided by total neighbors), "
    "preferential attachment (product of node degrees), the Adamic-Adar index (which gives "
    "more weight to rare common neighbors), and resource allocation (a similar weighting "
    "scheme). The intuition is simple: if two fields share many partner fields but have not "
    "yet appeared together, the structural conditions are ripe for convergence."
)

pdf.body_text(
    "The third category captures node-level popularity trends. For each node in a pair, we "
    "compute its recent degree (connections in the last three years), degree growth rate, "
    "recent paper volume, and paper growth rate. A field that is rapidly gaining connections "
    "is more likely to form new ones."
)

pdf.body_text(
    "The fourth category is the semantic cosine similarity between the two nodes' 768-dimensional "
    "embeddings, providing a content-based signal alongside the structural features."
)

pdf.subsection_title("3.3 Scoring Methods")

pdf.body_text(
    "We evaluated several scoring approaches. As baselines, we tested individual features "
    "in isolation: semantic similarity alone, common neighbors alone, Jaccard coefficient, "
    "Adamic-Adar index, and preferential attachment. We then tested composite methods: a "
    "hand-tuned weighted combination of all features, a logistic regression model that "
    "learns optimal feature weights from the validation data, a modified embedding approach "
    "that concatenates node-level graph features to the semantic embeddings before computing "
    "cosine similarity, and a combined score that blends modified embedding similarity with "
    "structural features."
)

pdf.body_text(
    "The modified embedding approach follows the idea proposed in our project meetings: take "
    "the original 768-dimensional semantic embedding for each node, append normalized graph "
    "features (degree, growth rate, paper volume, paper growth), re-normalize the combined "
    "vector, and then compute cosine similarity between pairs. We tested various scaling "
    "factors for the appended features to control their relative influence."
)

# ═══════════════════════════════════════════════════
# 4. RESULTS
# ═══════════════════════════════════════════════════
pdf.add_page()
pdf.section_title("4. Results")

pdf.subsection_title("4.1 Validation Results (2016 to 2020)")

pdf.body_text(
    "The table below shows the performance of all methods on the validation set, where we "
    "predict 72,138 new edges that appeared between 2016 and 2020."
)

cols = ["Method", "AUC-ROC", "Avg Prec", "P@100", "P@1K"]
widths = [55, 25, 25, 25, 25]
pdf.table_header(cols, widths)
rows = [
    ("Semantic Similarity", "0.718", "0.455", "0.660", "0.671"),
    ("Common Neighbors", "0.904", "0.759", "0.990", "0.979"),
    ("Jaccard Coefficient", "0.793", "0.604", "0.890", "0.924"),
    ("Adamic-Adar", "0.910", "0.772", "0.990", "0.982"),
    ("Pref. Attachment", "0.838", "0.629", "0.950", "0.914"),
    ("Hand-Tuned Weighted", "0.893", "0.753", "1.000", "0.984"),
    ("Logistic Regression", "0.933", "0.823", "0.990", "0.981"),
    ("Modified Embeddings", "0.716", "0.456", "0.740", "0.705"),
    ("Combined (Emb+Graph)", "0.896", "0.757", "0.990", "0.984"),
]
for row in rows:
    hl = row[0] == "Logistic Regression"
    pdf.table_row(row, widths, highlight=hl)

pdf.ln(4)
pdf.body_text(
    "The logistic regression approach achieves the highest AUC-ROC of 0.933 and average "
    "precision of 0.823. Among individual features, Adamic-Adar performs best at 0.910. "
    "Semantic similarity alone achieves only 0.718, confirming that the embeddings are too "
    "uniform to effectively distinguish potential new edges from non-edges."
)

pdf.add_figure(f"{PLOTS}/5_roc_pr_curves.png", "Figure 3: ROC and Precision-Recall curves on the validation set.", w=175)

pdf.subsection_title("4.2 Feature Importance")

pdf.body_text(
    "The logistic regression coefficients reveal a clear hierarchy of predictive importance. "
    "The Adamic-Adar index and common neighbors dominate with absolute coefficients of 14.6 "
    "and 12.3 respectively, followed by resource allocation at 4.5. Node degree and "
    "preferential attachment contribute moderately. Semantic similarity has a small positive "
    "coefficient of 0.44, confirming it adds some value but is not the primary driver. "
    "All pair history features (counts, momentum, volatility) receive exactly zero weight, "
    "which makes sense because new edges have no prior history."
)

pdf.add_figure(f"{PLOTS}/6_feature_importance.png", "Figure 4: Feature importance from logistic regression coefficients.", w=130)

pdf.subsection_title("4.3 Test Results (2021 to 2025)")

pdf.body_text(
    "The final evaluation on the test set (97,835 new edges from 2021 to 2025) confirms "
    "that our results generalize well. Performance drops are minimal across all methods, "
    "indicating that the temporal patterns learned from the training period remain stable."
)

cols2 = ["Method", "AUC-ROC", "Avg Prec", "P@100", "P@1K"]
pdf.table_header(cols2, widths)
test_rows = [
    ("Semantic Similarity", "0.717", "0.444", "0.660", "0.654"),
    ("Common Neighbors", "0.900", "0.728", "0.970", "0.919"),
    ("Adamic-Adar", "0.905", "0.737", "0.970", "0.920"),
    ("Hand-Tuned Weighted", "0.900", "0.743", "0.970", "0.928"),
    ("Logistic Regression", "0.924", "0.781", "0.940", "0.936"),
    ("Modified Embeddings", "0.716", "0.444", "0.670", "0.676"),
    ("Combined (Emb+Graph)", "0.904", "0.745", "0.970", "0.928"),
]
for row in test_rows:
    hl = row[0] == "Logistic Regression"
    pdf.table_row(row, widths, highlight=hl)

pdf.ln(4)

pdf.add_figure(f"{PLOTS}/8_val_vs_test.png", "Figure 5: Validation versus test performance showing consistent generalization.", w=120)

pdf.body_text(
    "The logistic regression model achieves 0.924 AUC-ROC on the test set compared to "
    "0.933 on validation, a drop of less than 1 percentage point. Precision at the top "
    "1,000 predictions remains above 93%, meaning that if we predict the 1,000 most likely "
    "new field pairings, over 930 of them actually appear in the 2021 to 2025 period."
)

# ═══════════════════════════════════════════════════
# 5. ANALYSIS
# ═══════════════════════════════════════════════════
pdf.section_title("5. Analysis and Discussion")

pdf.subsection_title("5.1 Why Graph Structure Beats Semantic Similarity")

pdf.body_text(
    "The most striking finding is that simple graph topology features outperform semantic "
    "embeddings by a wide margin. The reason becomes clear when we examine the embedding "
    "space. The average cosine similarity between any two random nodes is 0.88, meaning "
    "nearly all concepts are already clustered tightly together in the 768-dimensional space. "
    "When everything is similarly close, cosine similarity cannot distinguish which pairs "
    "will actually form connections."
)

pdf.add_figure(f"{PLOTS}/4_embedding_similarity.png",
               "Figure 6: Cosine similarity distribution showing the narrow, high-similarity clustering.", w=100)

pdf.body_text(
    "Graph structural features, on the other hand, vary enormously across pairs. Some pairs "
    "share 300 common neighbors while others share none. This variation provides the "
    "discriminative power needed for prediction. The feature distribution plots below show "
    "how clearly structural features separate positive pairs (future edges) from negatives "
    "(non-edges), while semantic similarity distributions overlap almost completely."
)

pdf.add_figure(f"{PLOTS}/12_feature_distributions.png",
               "Figure 7: Feature distributions for positive (new edges) versus negative (non-edges) pairs.", w=175)

pdf.subsection_title("5.2 The Modified Embedding Approach")

pdf.body_text(
    "The original project idea was to modify the semantic embeddings by incorporating graph "
    "context features, then use distance or clustering in the modified space to predict new "
    "edges. We tested this by concatenating four node-level features (recent degree, degree "
    "growth, recent papers, paper growth) to each node's 768-dimensional embedding, "
    "normalizing the result, and computing cosine similarity."
)

pdf.body_text(
    "This approach achieved an AUC-ROC of only 0.716, essentially identical to the semantic "
    "baseline. The problem is dimensional imbalance: four graph features appended to 768 "
    "embedding dimensions get overwhelmed. Even when we scaled the graph features by a "
    "factor of 50, the AUC dropped to 0.40 because the noise from poorly scaled features "
    "corrupted the semantic signal. There exists a narrow sweet spot around a scaling factor "
    "of 0.5 where the approach marginally improves, but the gain is negligible."
)

pdf.body_text(
    "The t-SNE visualizations below illustrate this. The modified embeddings do show some "
    "reorganization compared to the original space (high-popularity nodes shift to certain "
    "regions), but the effect is too subtle to meaningfully improve pair-level prediction."
)

pdf.add_figure(f"{PLOTS}/10_tsne_modified.png",
               "Figure 8: t-SNE of modified embeddings, colored by hierarchy level (left) and popularity (right).", w=165)

pdf.subsection_title("5.3 What Drives New Interdisciplinary Fields")

pdf.body_text(
    "Our analysis reveals that new interdisciplinary connections emerge primarily through "
    "triadic closure. When two fields A and B each connect to many of the same partner "
    "fields but have not yet appeared together, the structural conditions strongly predict "
    "their future convergence. This aligns with sociological theories of network formation "
    "where shared context creates opportunities for new ties."
)

pdf.body_text(
    "The temporal evolution of top new edges supports this interpretation. Fields like "
    "\"Green Innovation\" paired with \"Industrial Policy\" and \"Bond\" show a pattern where "
    "they first appear in adjacent areas before rapidly growing in co-occurrence. The "
    "figure below shows the publication trajectories of several pairs that were correctly "
    "predicted as new edges in the test period."
)

pdf.add_figure(f"{PLOTS}/11_temporal_evolution.png",
               "Figure 9: Temporal evolution of top new edges that appeared in the test period (2021-2025).", w=170)

# ═══════════════════════════════════════════════════
# 6. FUTURE WORK
# ═══════════════════════════════════════════════════
pdf.section_title("6. Possible Extensions")

pdf.body_text(
    "Several directions could extend and strengthen this work. The most promising would be "
    "a more sophisticated embedding modification strategy. Rather than simple concatenation, "
    "one could learn a projection matrix that maps graph features into the same space as the "
    "semantic embeddings. This could be done with a small neural network that takes the graph "
    "feature vector and outputs a 768-dimensional adjustment to the original embedding. "
    "The key would be training this projection to maximize the distance between pairs that "
    "do and do not form edges, effectively learning how to integrate structural and semantic "
    "information in a principled way."
)

pdf.body_text(
    "Another extension is temporal modeling. Our current approach treats the training period "
    "as a single snapshot, but the graph evolves year by year. A recurrent or attention-based "
    "model over the yearly graph snapshots could capture momentum and acceleration patterns "
    "that our static features miss. For instance, if a pair's common neighbor count is rapidly "
    "increasing over the last three years, that trajectory might be more predictive than the "
    "current count alone."
)

pdf.body_text(
    "The feature set could also be expanded. We currently use five structural features, but "
    "there are many more graph-theoretic measures worth exploring: Katz index (which considers "
    "paths of all lengths between two nodes), SimRank (recursive similarity based on neighbor "
    "similarity), and community-based features (whether two nodes belong to the same detected "
    "community). Graph motif counts and local clustering coefficients could also provide "
    "additional signal."
)

pdf.body_text(
    "The evaluation could be made more realistic by weighting predictions by the eventual "
    "paper count. Currently we treat all new edges equally, but predicting a pair that will "
    "produce 500 papers is arguably more valuable than predicting one that produces a single "
    "paper. A weighted evaluation metric would better capture practical prediction utility."
)

pdf.body_text(
    "Finally, this approach could be extended beyond the Art and Business domains to the full "
    "OpenAlex concept hierarchy, which contains over 65,000 concepts across all of science. "
    "The structural features we identified should generalize, but the scale would require "
    "more efficient computation strategies, perhaps using sparse matrix operations or "
    "approximate nearest neighbor search for the embedding comparisons."
)

# ═══════════════════════════════════════════════════
# 7. CONCLUSION
# ═══════════════════════════════════════════════════
pdf.section_title("7. Conclusion")

pdf.body_text(
    "This project demonstrates that predicting new interdisciplinary field co-occurrences "
    "does not require deep learning. Using 22 carefully designed features from four categories "
    "(pair history, graph structure, node popularity, and semantic similarity), combined "
    "through a simple logistic regression, we achieve 0.924 AUC-ROC on a held-out test set "
    "spanning 2021 to 2025. Over 93% of our top 1,000 predictions correctly identify pairs "
    "that actually appeared as new co-occurrences."
)

pdf.body_text(
    "The most important finding is that graph structural features, particularly common "
    "neighbors and the Adamic-Adar index, are far more predictive than semantic embeddings "
    "for this task. Semantic similarity alone achieves only 0.717 AUC-ROC because the "
    "embedding space is too uniformly dense to discriminate. This suggests that for link "
    "prediction on academic knowledge graphs, understanding the topology of existing "
    "connections matters more than understanding the content of individual fields."
)

pdf.body_text(
    "The modified vector embedding approach, while theoretically appealing, faces a "
    "dimensional imbalance problem that limits its effectiveness. However, the combination "
    "of embedding similarity with structural features does produce strong results, "
    "suggesting that semantic information is complementary rather than primary. Future work "
    "on learned embedding projection could potentially unlock the full potential of this "
    "hybrid approach."
)

# ═══════════════════════════════════════════════════
# OUTPUT
# ═══════════════════════════════════════════════════
output_path = f"{OUT}/FoS_Link_Prediction_Report.pdf"
pdf.output(output_path)
print(f"Report saved to: {output_path}")
print(f"Size: {os.path.getsize(output_path) / 1024:.0f} KB")
print(f"Pages: {pdf.page_no()}")
