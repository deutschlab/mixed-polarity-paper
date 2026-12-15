# config.py
# Central path configuration for the fafb783-synapse-polarity pipeline.
#
# USAGE: Import at the top of any processing or figure script:
#   from config import RAW_DATA_DIR, DERIVED_DATA_DIR, SYNAPSE_TABLE_FTR, OUTPUT_DIR
#
# All paths resolve relative to the repository root so the pipeline is
# portable across machines — no hardcoded absolute paths in other scripts.

from pathlib import Path

# Repository root (resolved from this file's location)
ROOT = Path(__file__).parent.resolve()

# ── Data directories ────────────────────────────────────────────────────────
RAW_DATA_DIR      = ROOT / "data" / "raw"
LARVA_DATA_DIR    = ROOT / "data" / "larva"
DERIVED_DATA_DIR  = ROOT / "data" / "derived"
INTERMEDIATE_DIR  = ROOT / "data" / "intermediate"

# SWC skeleton files (one subfolder per neuron batch)
SWC_DIR = RAW_DATA_DIR / "swc" / "783"

# Sensory layer rank feather files
RANKS_DIR = RAW_DATA_DIR / "ranks"

# Methods library (shared utilities)
METHODS_DIR = ROOT / "methods"

# Output figure directory
OUTPUT_DIR = ROOT / "outputs"

# Which run of the pipeline the scripts build and read: "published" (the tables as delivered, in data/derived and
# data/intermediate, figures in outputs) or "rebuild" (a fresh run from step 01 on every skeleton). Under "rebuild",
# every table a step or a figure script writes, and every table they read that one of them writes, lives in
# data/derived_rebuild and data/intermediate_rebuild, figures in outputs_rebuild, so a fresh run can't write over a
# published table. Inputs no script here builds stay where they are (REBUILD_KEEPS_PUBLISHED below); the co-authors'
# tables, made from the published tables, have no rebuilt version, so their scripts stop (REBUILD_NOT_AVAILABLE;
# the 4E olfactory table moves too, and its only reader stops on the 4E table in that list anyway),
# except Majd's two per-synapse flag tables, which stay in data/raw (see MAXSI_NOT_AVAILABLE), and neuron_data.ftr,
# which stays in data/derived (REBUILD_KEEPS_PUBLISHED; its readers use only its nt_type and cell-type columns); the
# two bouton tables and the two Buhmann tables have a rebuilt version under "rebuild" + "maxsi" only.
# The split setting (SPLIT_METHOD, further down) applies on top: "rebuild" with "maxsi" gives data/derived_rebuild_maxsi
# (data/derived_rebuild_minfisherp and data/derived_rebuild_maxphi for the other two cut rules).
PIPELINE_RUN = "published"
PUBLISHED_DERIVED_DIR = DERIVED_DATA_DIR
if PIPELINE_RUN == "published":
    pass
elif PIPELINE_RUN == "rebuild":
    DERIVED_DATA_DIR = ROOT / "data" / "derived_rebuild"
    INTERMEDIATE_DIR = ROOT / "data" / "intermediate_rebuild"
    OUTPUT_DIR = ROOT / "outputs_rebuild"
else:
    raise ValueError(f'PIPELINE_RUN must be "published" or "rebuild", not {PIPELINE_RUN!r}')

# ── Key raw input files ──────────────────────────────────────────────────────
PRINCETON_SYNAPSE_CSV  = RAW_DATA_DIR / "fafb_v783_princeton_synapse_table.csv"
NEURON_ANNOTATIONS_CSV = RAW_DATA_DIR / "Supplemental_file1_neuron_annotations.csv"
CELL_STATS_CSV         = RAW_DATA_DIR / "cell_stats.csv"

# ── Key derived table files ──────────────────────────────────────────────────
SYNAPSE_TABLE_FTR         = DERIVED_DATA_DIR / "synapses_783_article_princeton.ftr"
SYNAPSE_TABLE_RAW_FTR     = DERIVED_DATA_DIR / "synapses_783_article_princeton_raw.ftr"  # the version without self-synapses; see RAW_TABLE_KEEP_SELF_SYNAPSES at the end
NEURON_TABLE_FTR          = DERIVED_DATA_DIR / "neuron_data_full_article_princeton.ftr"
CONNECTIONS_TABLE_FTR     = DERIVED_DATA_DIR / (
    "connections_by_syn_type_reciprocal_types_filtered_article_princeton.ftr"
)
PCA_TABLE_FTR             = DERIVED_DATA_DIR / "neurons_pca_princeton.ftr"
SI_UPDATED_FTR            = DERIVED_DATA_DIR / "SI_updated.ftr"
SWC_DATA_FTR              = DERIVED_DATA_DIR / "swc_data.ftr"
RECI_PROP_FTR             = DERIVED_DATA_DIR / "reci_prop_princeton.ftr"
FULL_RECI_CONNECTIONS_FTR = DERIVED_DATA_DIR / (
    "full_reci_connections_article_filtered_princeton.ftr"
)

# ── Convenience aliases ──────────────────────────────────────────────────────
PROJECT_ROOT          = ROOT                  # alias
DATA_DIR              = ROOT / "data"
INTERMEDIATE_DATA_DIR = INTERMEDIATE_DIR      # alias
PROCESSED_DATA_DIR    = DERIVED_DATA_DIR      # alias
RESULTS_DIR           = OUTPUT_DIR            # alias  (figures + results share outputs/)
FIGURES_DIR           = OUTPUT_DIR            # alias
DOCS_DIR              = ROOT / "docs"

# ── Intermediate processing subdirectories ───────────────────────────────────
PROCESSED_SWC_DIR         = INTERMEDIATE_DIR / "processed_swc_data"
PROCESSED_BIG_NEURONS_DIR = INTERMEDIATE_DIR / "processed_big_neurons"
CONNECTORS_DIR            = INTERMEDIATE_DIR / "connectors"

# ── Reciprocity working directories ─────────────────────────────────────────
RECIPROCITY_DIR           = INTERMEDIATE_DIR / "reciprocity"
RECIPROCITY_MODELS_DIR    = RECIPROCITY_DIR  / "models"

# ── Filopodia analysis (fig7) ──────────────────────────────────────────────
FILOPODIA_DIR             = DERIVED_DATA_DIR / "filopodia"

# ── Additional raw input files ───────────────────────────────────────────────
CLASSIFICATION_CSV        = RAW_DATA_DIR / "classification.csv"
NEURONS_CSV               = RAW_DATA_DIR / "neurons.csv"
SYN_BOUTON_FTR            = RAW_DATA_DIR / "syn_bouton_filopodia.ftr"
SYN_BOUTON_NEW_FTR        = RAW_DATA_DIR / "syn_bouton_filopodia(new).ftr"   # SYN_BOUTON_FTR with bouton_on_pre set to 0 where the presynaptic cell is not in BOUTON_TABLE_FTR, and filopodia_on_post set to 0 where the postsynaptic cell is not; read by Fig 7H and 7J (the plain table is the one the published 7J was drawn from, this one gives the published 7H)
# ── Additional intermediate/derived files ───────────────────────────────────
SYNAPSE_NON_PROCESSED_FTR     = DERIVED_DATA_DIR / "synapses_783_non_processed_princeton.ftr"
PRE_CONNECTORS_FTR            = CONNECTORS_DIR / "pre_connectors_princeton.ftr"
POST_CONNECTORS_FTR           = CONNECTORS_DIR / "post_connectors_princeton.ftr"
PRE_CONNECTORS_BIGN_FTR       = CONNECTORS_DIR / "pre_connectors_princeton_bign.ftr"
POST_CONNECTORS_BIGN_FTR      = CONNECTORS_DIR / "post_connectors_princeton_bign.ftr"
SYNAPSES_PRE_MERGE_FTR        = CONNECTORS_DIR / "synapses_pre_merge_princeton.ftr"
RECIPROCITY_LIST_FTR          = DERIVED_DATA_DIR / "reciprocity_list_full_article_princeton.ftr"
CONNECTIONS_FILTERED_FTR      = DERIVED_DATA_DIR / "connections_by_syn_type_filtered_article_princeton.ftr"
CONNECTIONS_RECI_FILTERED_FTR = DERIVED_DATA_DIR / "connections_by_syn_type_reciprocal_filtered_article_princeton.ftr"
RF_MODEL_PKL                  = RECIPROCITY_MODELS_DIR / "final_random_forest_model_princeton.pkl"
PC1_TABLE_CSV                 = DERIVED_DATA_DIR / "PC1_table.csv"
FIG4_HELDOUT_MODELS_FTR       = DERIVED_DATA_DIR / "fig4_heldout_models.ftr"      # figures/fig4/fig4_heldout_models.py
FIG4_HELDOUT_CONFUSION_FTR    = DERIVED_DATA_DIR / "fig4_heldout_confusion.ftr"   # the same script, for 4A
FIG4_HELDOUT_FEATURES_CONFUSION_FTR = DERIVED_DATA_DIR / "fig4_heldout_features_confusion.ftr"   # the same script, for 3J
FIG4_HELDOUT_FEATURES_IMPORTANCE_FTR = DERIVED_DATA_DIR / "fig4_heldout_features_importance.ftr"   # the same script, for 3-S2 E
LARVA_4D_RESULTS_FTR          = DERIVED_DATA_DIR / "larva_4d_results.ftr"         # figures/fig4/larva_syntype_x_pc1_map.py
LARVA_4D_CONFUSION_FTR        = DERIVED_DATA_DIR / "larva_4d_confusion.ftr"       # the same script
PC1_TABLE_PREDICTIONS_CSV     = DERIVED_DATA_DIR / "PC1_table_with_predictions.csv"

# --- fig2 additional data paths ---
NEURON_TABLE_NONP_FTR         = DERIVED_DATA_DIR / "neuron_data_full_article.ftr"
SYNAPSE_TABLE_NONP_FTR        = DERIVED_DATA_DIR / "synapses_783_article.ftr"
NEUROPIL_SYNAPSE_CSV          = RAW_DATA_DIR / "Cloud_SQL_fw_mat783_synapses_v3_neuropil.csv"
LARVA_SYNAPSES_FTR            = LARVA_DATA_DIR / "output" / "all_synapses_unprocess_larva_th0.9_SI_filt_issue_solved.ftr"
LARVA_SI_FTR                  = LARVA_DATA_DIR / "results" / "SI_list_larva_th_0.9_linker_SI_filt_issue_solved"

# --- larva processing raw inputs (Winding et al. 2023) ---
LARVA_RAW_DIR             = LARVA_DATA_DIR / "raw"
LARVA_SWC_DIR             = LARVA_RAW_DIR / "swc" / "all_neurons"   # SWC skeletons (one per neuron)
LARVA_SYNAPSE_TABLE_CSV   = LARVA_RAW_DIR / "synapse_table.csv"     # raw larval synapse table
LARVA_NEURON_LIST_CSV     = LARVA_RAW_DIR / "n_list3.csv"           # neuron filter list

# --- larva processing intermediates ---
LARVA_CONNECTORS_PKL          = LARVA_DATA_DIR / "output" / "connectors_th0.9_SI_filt_issue_solved.pkl"
LARVA_PRE_CONNECTORS_FTR      = LARVA_DATA_DIR / "output" / "pre_connectors_larva_th0.9_SI_filt_issue_solved.ftr"
LARVA_POST_CONNECTORS_FTR     = LARVA_DATA_DIR / "output" / "post_connectors_larva_th0.9_SI_filt_issue_solved.ftr"
LARVA_SYNAPSES_PRE_MERGE_FTR  = LARVA_DATA_DIR / "output" / "synapses_pre_merge_larva_th0.9_SI_filt_issue_solved.ftr"

# --- fig5 additional data paths ---
CONNECTIONS_TABLE_NONP_FTR    = DERIVED_DATA_DIR / "connections_by_syn_type_reciprocal_types_filtered_article.ftr"
NEURONS_NT_BWF_FTR            = DERIVED_DATA_DIR / "neurons_nt_bwf_frac.ftr"   # written by figures/fig7/fig7i_filopodia_fraction_x_nt.py

# --- Fig 4E of the revision (figures/fig4/syntype_x_pathway_layers.py; made outside this repository, no script here writes them) ---
PER_TYPE_SUMMARY_CSV          = DERIVED_DATA_DIR / "ex_table_npil_comp_pre_post_hiSI_PerTypeSummary.csv"   # one row per pre type, post type and comp, with its synapse count and one npil label; rows kept where the mean SI over the row's records, and over its two types' records, is >= 0.1
OLFACTORY_CLASS_NEUROPIL_CSV  = DERIVED_DATA_DIR / "Olfactory_ClassNeuropilStats.csv"   # printed only

# --- alternative split methods (processing/08_alternative_split_methods.py) ---
ALT_SPLIT_BATCH_DIR           = INTERMEDIATE_DIR / "alternative_to_SI" / "all_neurons_batches"
SI_COMPARISONS_FTR            = DERIVED_DATA_DIR / "SI_comparisons.ftr"

# --- Fig 7 SI simulation (written by figures/fig7/si_sim_*.py, read by figures/fig7/si_comb_analysis.py) ---
FILOPODIA_NODES_BASELINE_FTR     = FILOPODIA_DIR / "nodes_baseline.ftr"
FILOPODIA_NODES_NO_FILOPODIA_FTR = FILOPODIA_DIR / "nodes_no_filopodia.ftr"
FILOPODIA_NODES_SAMPLEOUT_FTR    = FILOPODIA_DIR / "nodes_sampleout.ftr"

# --- Fig 7 bouton tables (the published ones were made outside this repository) ---
# Read by the figures/fig7/fig7*.py panel scripts (and BOUTON_TABLE_FTR's neuron column by si_comb_analysis.py). One row per bouton (neuron, cluster),
# and one row per bouton with a postsynaptic terminal (neuron, bwf); the published ones carry NEURON_TABLE_FTR's SI
# (13 bouton neurons are not in that table), the MaxSI ones the MaxSI synapse table's SI_pre (equal, cell for cell, to
# step 09's SI_updated.ftr). Their neuron and bwf columns read back as pandas' nullable Int64.
# No script writes the published two; processing/bouton_maxsi_tables.py writes the MaxSI ones under these names
# (BOUTON_TABLE_FTR and BOUTON_FILOPODIA_TABLE_FTR are in MAXSI_SWITCHED below). The other tables here have no writer.
BOUTON_TABLE_FTR              = DERIVED_DATA_DIR / "b_table_full_prince(new)_filtered.ftr"
BOUTON_FILOPODIA_TABLE_FTR    = DERIVED_DATA_DIR / "bwf_table_full_prince(new)_filtered.ftr"
FILOPODIA_RECIPROCAL_FTR      = DERIVED_DATA_DIR / "filopodia_reciprocal.ftr"
FILOPODIA_FILTERED_FTR        = DERIVED_DATA_DIR / "filopodia_filtered.ftr"
BOUTON_INERTIA_FTR            = DERIVED_DATA_DIR / "inertia_all.ftr"
NEURON_DATA_FTR               = DERIVED_DATA_DIR / "neuron_data.ftr"   # neuron metadata with neurons.csv's nt_type, class and sub_class; not NEURON_TABLE_FTR. Its SI equals the Buhmann neuron table's to 0.001 for 111,525 of the 129,903 cells they share; read by fig7e, fig7i and fig7s2b (nt_type, sub_class) and by the revised Fig 4E script (class, primary_type, cell_type); none reads its SI
SYNAPSES_NO_SELF_FTR          = DERIVED_DATA_DIR / "t2.ftr"           # a subset of SYNAPSE_TABLE_FTR (which has no self-synapses): 1,029,925 whole (pre, post) connections, 5,727,011 synapses, are left out, for a reason not known
CONSOLIDATED_CELL_TYPES_CSV   = RAW_DATA_DIR / "consolidated_cell_types.csv.gz"   # Codex download
MSB_EXCLUDED_TYPES_CSV        = RAW_DATA_DIR / "msb_excluded_cell_types.csv"   # the cell types left out of the bouton tables, with their kind (included in the repository); checked by tools/check_msb_exclusion.py

# --- raw synapse table (built by processing/build_raw_synapse_table.py from PRINCETON_SYNAPSE_CSV) ---
# Two versions: without self-synapses (as steps 01/02a and the authors' original split-method script use the synapses;
# the default) and with them. A cell split without them gives the SI in SI_updated.ftr and SI_comparisons.ftr;
# split with them, it gives the SI in the delivered neuron table (the same on 30 of 30 cells checked).
# This switch decides which file SYNAPSE_TABLE_RAW_FTR points to, for every script that reads it: steps 08 and 09;
# processing/buhmann_maxsi_labels.py (through its folder); the figure scripts
# figures/fig1/create_split_axon_dendrite_princeton.py and figures/split_methods/skeleton_comparisons.py,
# skeleton_comparisons_kc.py and method_examples.py; and the tools check_split_methods_on_subset.py,
# check_step09_failures.py and compare_split_runs.py. processing/bouton_maxsi_tables.py and
# tools/check_raw_synapse_table.py read the named versions below directly, whatever the switch says.
RAW_TABLE_KEEP_SELF_SYNAPSES     = False
SYNAPSE_TABLE_RAW_NO_SELF_FTR    = SYNAPSE_TABLE_RAW_FTR   # the name set above
SYNAPSE_TABLE_RAW_WITH_SELF_FTR  = DERIVED_DATA_DIR / "synapses_783_article_princeton_raw_with_self.ftr"
SYNAPSE_TABLE_RAW_FTR = (SYNAPSE_TABLE_RAW_WITH_SELF_FTR if RAW_TABLE_KEEP_SELF_SYNAPSES
                         else SYNAPSE_TABLE_RAW_NO_SELF_FTR)

# Under PIPELINE_RUN = "rebuild": inputs that no step of the fresh run builds, read from where they are now:
# the two raw synapse tables (built from the Codex CSV by build_raw_synapse_table.py, whatever the run) and
# neuron_data.ftr (made outside this repository; its readers, fig7e, fig7i, fig7s2b and the revised Fig 4E script,
# use only its nt_type and cell-type columns, none of which a run here changes). swc_data.ftr is not among them:
# processing/build_swc_data.py builds it, into data/derived_rebuild under "rebuild".
REBUILD_KEEPS_PUBLISHED = ["SYNAPSE_TABLE_RAW_NO_SELF_FTR", "SYNAPSE_TABLE_RAW_WITH_SELF_FTR",
                           "SYNAPSE_TABLE_RAW_FTR", "NEURON_DATA_FTR"]
if PIPELINE_RUN == "rebuild":
    for _name in REBUILD_KEEPS_PUBLISHED:
        globals()[_name] = PUBLISHED_DERIVED_DIR / Path(globals()[_name]).name
    del _name

# step 05 builds the neuron table here, then writes NEURON_TABLE_FTR and deletes this copy
NEURON_TABLE_PARTIAL_FTR = NEURON_TABLE_FTR.with_name(NEURON_TABLE_FTR.stem + "_partial.ftr")

# --- MaxSI, MinFisherP and MaxPhi splits (processing/09_maxsi_synapse_labels.py) ---
# Step 09 cuts every cell of NEURON_TABLE_SFC_FTR at one node, labels each synapse end A or D, and writes three tables
# in the format of the SFC ones: the synapse and neuron tables below and the method's SI table. Its METHOD setting
# picks the node: "maxsi" the highest SI, "minfisherp" the lowest Fisher p, "maxphi" the highest |phi|, all
# from the node table step 08 also uses; ties go to the first node in that table's order.
# Every table built on one of these splits lives in a folder of its own: the published folder's name with "_maxsi",
# "_minfisherp" or "_maxphi" added (data/derived/ -> data/derived_maxsi/, data/intermediate/ ->
# data/intermediate_maxsi/), under the same file name. So no step run under one of them can write over a published
# table, or over another method's.
def _method_path(p, method):
    rel = Path(p).relative_to(DATA_DIR)
    return DATA_DIR / (rel.parts[0] + "_" + method) / Path(*rel.parts[1:])


def _maxsi_path(p):
    return _method_path(p, "maxsi")


MAXSI_LABEL_BATCH_DIR    = _maxsi_path(INTERMEDIATE_DIR / "maxsi_labels" / "batches")
MAXSI_SUBSET_DIR         = _maxsi_path(INTERMEDIATE_DIR / "maxsi_labels" / "subset")   # step 09 with ONLY_LOCAL_SKELETONS: batches and the three tables, for checking only
MAXSI_SYNAPSE_TABLE_FTR  = _maxsi_path(SYNAPSE_TABLE_FTR)
MAXSI_NEURON_TABLE_FTR   = _maxsi_path(NEURON_TABLE_FTR)
MINFISHERP_LABEL_BATCH_DIR   = _method_path(INTERMEDIATE_DIR / "minfisherp_labels" / "batches", "minfisherp")
MINFISHERP_SUBSET_DIR        = _method_path(INTERMEDIATE_DIR / "minfisherp_labels" / "subset", "minfisherp")
MINFISHERP_SYNAPSE_TABLE_FTR = _method_path(SYNAPSE_TABLE_FTR, "minfisherp")
MINFISHERP_NEURON_TABLE_FTR  = _method_path(NEURON_TABLE_FTR, "minfisherp")
MAXPHI_LABEL_BATCH_DIR       = _method_path(INTERMEDIATE_DIR / "maxphi_labels" / "batches", "maxphi")
MAXPHI_SUBSET_DIR            = _method_path(INTERMEDIATE_DIR / "maxphi_labels" / "subset", "maxphi")
MAXPHI_SYNAPSE_TABLE_FTR     = _method_path(SYNAPSE_TABLE_FTR, "maxphi")
MAXPHI_NEURON_TABLE_FTR      = _method_path(NEURON_TABLE_FTR, "maxphi")

# --- larval MaxSI split (processing/larva/larva_maxsi_labels.py) ---
# The larval cells cut as step 09 cuts the adult ones. The SI and synapse tables are written in the layout of the
# SFC larval tables above, under the same file names in data/larva_maxsi/, so Figure 2A reads them under
# SPLIT_METHOD = "maxsi" (LARVA_SI_FTR and LARVA_SYNAPSES_FTR are in MAXSI_SWITCHED below).
LARVA_SWC_NAVIS_DIR      = LARVA_DATA_DIR / "swc_navis"   # the larval skeletons converted to the form navis reads
LARVA_MAXSI_SI_FTR       = _maxsi_path(LARVA_SI_FTR)
LARVA_MAXSI_SYNAPSES_FTR = _maxsi_path(LARVA_SYNAPSES_FTR)
LARVA_MAXSI_SUMMARY_FTR  = LARVA_MAXSI_SYNAPSES_FTR.parent / "larva_maxsi_summary.ftr"    # the cut of each cell
LARVA_MAXSI_FAILURES_FTR = LARVA_MAXSI_SYNAPSES_FTR.parent / "larva_maxsi_failures.ftr"   # cells whose split failed
LARVA_MAXSI_PC1_FTR      = LARVA_MAXSI_SYNAPSES_FTR.parent / "larva_maxsi_pc1.ftr"        # processing/larva/larva_pc1.py

# --- Buhmann synapses on the MaxSI split (processing/buhmann_maxsi_labels.py) ---
# The published Buhmann tables (Buhmann synapse detection, SFC split; the tables NEURON_TABLE_NONP_FTR and
# SYNAPSE_TABLE_NONP_FTR name under "sfc") are read from the published folder whatever PIPELINE_RUN is. The step
# labels their synapses with the cut step 09 chose for each cell and writes NEURON_TABLE_NONP_FTR and
# SYNAPSE_TABLE_NONP_FTR under "maxsi" (in MAXSI_SWITCHED below).
BUHMANN_SYNAPSE_SFC_FTR  = PUBLISHED_DERIVED_DIR / "synapses_783_article.ftr"
BUHMANN_NEURON_SFC_FTR   = PUBLISHED_DERIVED_DIR / "neuron_data_full_article.ftr"
BUHMANN_MAXSI_LABEL_BATCH_DIR = _maxsi_path(INTERMEDIATE_DIR / "buhmann_maxsi_labels" / "batches")
BUHMANN_MAXSI_SUBSET_DIR      = _maxsi_path(INTERMEDIATE_DIR / "buhmann_maxsi_labels" / "subset")   # a run on listed cells only, for checking

# --- Fig 7 bouton tables on the MaxSI split (processing/bouton_maxsi_tables.py) ---
# The step reads these from the published folder whatever PIPELINE_RUN and SPLIT_METHOD are, and writes
# BOUTON_TABLE_FTR and BOUTON_FILOPODIA_TABLE_FTR under "rebuild" + "maxsi" (it stops under any other setting), and
# BOUTON_MAXSI_LOG_TXT (set at the end of this file). CLUSTER_INFO_FILTERED_FTR is the authors' per-synapse
# bouton table (one row per presynaptic synapse: neuron, cluster, synapse_id, partner_id, x, y, z, and a comp the step
# doesn't use; no script here writes it); with FILOPODIA_FILTERED_PUBLISHED_FTR it gives each synapse its bouton,
# which does not use the split. The published synapse table and the two published bouton tables are the step's
# check: its rules on the first must give the other two.
CLUSTER_INFO_FILTERED_FTR             = PUBLISHED_DERIVED_DIR / "cluster_info_filtered.ftr"
FILOPODIA_FILTERED_PUBLISHED_FTR      = PUBLISHED_DERIVED_DIR / "filopodia_filtered.ftr"
BOUTON_TABLE_PUBLISHED_FTR            = PUBLISHED_DERIVED_DIR / "b_table_full_prince(new)_filtered.ftr"
BOUTON_FILOPODIA_TABLE_PUBLISHED_FTR  = PUBLISHED_DERIVED_DIR / "bwf_table_full_prince(new)_filtered.ftr"
SYNAPSE_TABLE_PUBLISHED_FTR           = PUBLISHED_DERIVED_DIR / "synapses_783_article_princeton.ftr"

# Which split the scripts read: "sfc" (the published synapse flow centrality split, steps 01-05), or "maxsi",
# "minfisherp" or "maxphi" (step 09 run with that METHOD). Steps 04 and 05 always write the SFC tables and
# SI_updated.ftr, and step 09 always reads them (the *_SFC_FTR names). Under "maxsi", the two tables and every table
# built from them (by steps 06 and 07 and by the figure scripts that write a table) point into the _maxsi folders,
# under the same file names. SI_UPDATED_FTR does too, and step 09 writes it there (MAXSI_SI_UPDATED_FTR, root_id and
# the MaxSI SI of every cell it labels). "minfisherp" and "maxphi" do the same with their own folders and tables.
# Steps 08 and phi_threshold.py always read the SFC tables, since their output doesn't depend on the split. Raw
# tables, skeletons and annotations stay where they are; the co-authors' tables are in MAXSI_NOT_AVAILABLE below,
# except the two bouton tables and the two Buhmann tables, which have a MaxSI version under "rebuild" + "maxsi" only
# (listed here; under "published" + "maxsi" their folder, data/derived_maxsi, has no such file).
SPLIT_METHOD = "sfc"
SYNAPSE_TABLE_SFC_FTR = SYNAPSE_TABLE_FTR   # the names set above
NEURON_TABLE_SFC_FTR  = NEURON_TABLE_FTR
SI_UPDATED_SFC_FTR    = SI_UPDATED_FTR      # step 05 writes it under this name, so the switch never moves its output
MAXSI_SI_UPDATED_FTR  = _maxsi_path(SI_UPDATED_SFC_FTR)   # step 09; the same path as SI_UPDATED_FTR under "maxsi"
MINFISHERP_SI_UPDATED_FTR = _method_path(SI_UPDATED_SFC_FTR, "minfisherp")   # likewise under "minfisherp"
MAXPHI_SI_UPDATED_FTR     = _method_path(SI_UPDATED_SFC_FTR, "maxphi")       # likewise under "maxphi"
MAXSI_SWITCHED = [
    "SYNAPSE_TABLE_FTR", "NEURON_TABLE_FTR", "SI_UPDATED_FTR",
    # step 06
    "RECIPROCITY_LIST_FTR", "FULL_RECI_CONNECTIONS_FTR",
    "CONNECTIONS_FILTERED_FTR", "CONNECTIONS_RECI_FILTERED_FTR", "CONNECTIONS_TABLE_FTR",
    # step 07 (step 08 always reads the SFC cells, so its table doesn't switch)
    "PCA_TABLE_FTR",
    # the Buhmann tables (processing/buhmann_maxsi_labels.py writes the MaxSI ones)
    "NEURON_TABLE_NONP_FTR", "SYNAPSE_TABLE_NONP_FTR",
    # the two Fig 7 bouton tables (processing/bouton_maxsi_tables.py writes the MaxSI ones, under "rebuild" + "maxsi"
    # only; there is no MinFisherP or MaxPhi version, so under those the panels that read them stop)
    "BOUTON_TABLE_FTR", "BOUTON_FILOPODIA_TABLE_FTR",
    # tables figure scripts write
    "PC1_TABLE_CSV", "PC1_TABLE_PREDICTIONS_CSV", "FIG4_HELDOUT_MODELS_FTR", "FIG4_HELDOUT_CONFUSION_FTR", "FIG4_HELDOUT_FEATURES_CONFUSION_FTR", "FIG4_HELDOUT_FEATURES_IMPORTANCE_FTR", "LARVA_4D_RESULTS_FTR", "LARVA_4D_CONFUSION_FTR", "RECI_PROP_FTR", "NEURONS_NT_BWF_FTR",
    "FILOPODIA_NODES_BASELINE_FTR", "FILOPODIA_NODES_NO_FILOPODIA_FTR", "FILOPODIA_NODES_SAMPLEOUT_FTR",
    "RF_MODEL_PKL",
    # the larval tables of Figure 2A (processing/larva/larva_maxsi_labels.py writes the MaxSI ones; there is no
    # larval MinFisherP or MaxPhi split, so under those the figure stops)
    "LARVA_SI_FTR", "LARVA_SYNAPSES_FTR",
]
# Tables that exist only for the SFC split (or for Buhmann's synapses): Majd's other Fig 7 tables (filopodia,
# inertia, t2), Dudi's 4E table and the Buhmann connection table, which no script reads. There is no MaxSI
# version, so under "maxsi" they point into the _maxsi folders too, where nothing writes them: a script that reads one
# stops, instead of drawing an SFC panel among the MaxSI ones. Don't copy the SFC files there to make such a script
# run. Three tables stay where they are: neuron_data.ftr (its scripts use only nt_type and cell-type columns; it stays
# under "rebuild" too, REBUILD_KEEPS_PUBLISHED) and Majd's two
# per-synapse flag tables, SYN_BOUTON_FTR and SYN_BOUTON_NEW_FTR. A flag says whether a synapse's presynaptic end is in
# a bouton and whether its postsynaptic end is on a filopodium; it comes from the skeleton and doesn't use the split.
# The flags cover the published synapse table's synapses only, so Fig 7H and the three 7J si_sim scripts leave out the synapses
# of any other table that have no flag (on data/derived_rebuild_maxsi, the 760,723 synapses with an end in one of the
# 52 cells the published table lacks; their partners' counts lose those synapses too). The same holds under "minfisherp" and "maxphi", with their folders.
MAXSI_NOT_AVAILABLE = [
    "FILOPODIA_FILTERED_FTR", "FILOPODIA_RECIPROCAL_FTR",
    "BOUTON_INERTIA_FTR", "SYNAPSES_NO_SELF_FTR",
    "PER_TYPE_SUMMARY_CSV", "CONNECTIONS_TABLE_NONP_FTR",
]
# Under PIPELINE_RUN = "rebuild" the same co-authors' tables have no rebuilt version either (they were made from the
# published tables). Those in data/derived already point into data/derived_rebuild, where nothing writes them; any in
# data/raw would be moved into data/raw_rebuild here (the list has none: the two flag tables in data/raw stay, as above).
# So their scripts stop rather than mix published and rebuilt tables. The two bouton tables and the two Buhmann tables
# have a rebuild under "rebuild" + "maxsi" only (processing/bouton_maxsi_tables.py, processing/buhmann_maxsi_labels.py)
# and none under "rebuild" + "sfc"; they are on the list too: like every entry outside data/raw, the loop below moves
# no path for them.
REBUILD_NOT_AVAILABLE = MAXSI_NOT_AVAILABLE + ["BOUTON_TABLE_FTR", "BOUTON_FILOPODIA_TABLE_FTR",
                                               "NEURON_TABLE_NONP_FTR", "SYNAPSE_TABLE_NONP_FTR"]
if PIPELINE_RUN == "rebuild":
    for _name in REBUILD_NOT_AVAILABLE:
        _p = Path(globals()[_name])
        if _p.is_relative_to(RAW_DATA_DIR):
            globals()[_name] = DATA_DIR / "raw_rebuild" / _p.relative_to(RAW_DATA_DIR)
    del _name, _p
if SPLIT_METHOD == "sfc":
    pass
elif SPLIT_METHOD in ("maxsi", "minfisherp", "maxphi"):
    for _name in MAXSI_SWITCHED + MAXSI_NOT_AVAILABLE:
        globals()[_name] = _method_path(globals()[_name], SPLIT_METHOD)
    del _name
    # outputs_maxsi (outputs_rebuild_maxsi under "rebuild"), and likewise for the other two
    OUTPUT_DIR = OUTPUT_DIR.with_name(OUTPUT_DIR.name + "_" + SPLIT_METHOD)
    RESULTS_DIR = FIGURES_DIR = OUTPUT_DIR   # the two aliases set above
else:
    raise ValueError(f'SPLIT_METHOD must be "sfc", "maxsi", "minfisherp" or "maxphi", not {SPLIT_METHOD!r}')

# The log of processing/bouton_maxsi_tables.py: everything the step prints, appended run after run (under "rebuild" +
# "maxsi", the only setting it runs under, outputs_rebuild_maxsi/tools/bouton_maxsi_tables/).
BOUTON_MAXSI_LOG_TXT = OUTPUT_DIR / "tools" / "bouton_maxsi_tables" / "bouton_maxsi_tables_log.txt"


def refuse_published_run(step):
    """Stop a pipeline step when PIPELINE_RUN is "published".

    Steps 01 to 07 and build_swc_data.py write their tables to the paths set above. Under "published" those are the published tables in
    data/intermediate, data/derived (and data/derived_maxsi under SPLIT_METHOD = "maxsi", likewise for "minfisherp"
    and "maxphi"). Some are writable and would be overwritten without a word; others were delivered read-only by the co-authors, but a write through a temporary
    file and a rename (os.replace, as steps 01, 02b, 03 and 04 do) replaces a read-only file in a writable folder without an error
    too. A fresh run of the pipeline goes to the _rebuild folders, under PIPELINE_RUN = "rebuild".
    """
    if PIPELINE_RUN == "published":
        raise SystemExit(f'{step} would write over the published tables (PIPELINE_RUN = "published"). '
                         'Set PIPELINE_RUN = "rebuild" in config.py to run it.')
