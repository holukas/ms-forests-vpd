"""
Figure 3 and Supplementary Fig. 3: the driver effects along the eight stress stages.

The main stage order (Figure 3) lets temperature rise and soil water fall step by step
while VPD stays below its extreme cutoff, and adds extreme VPD at Stage 8. The mirrored
order (Supplementary Fig. 3, VARIANT = "mirrored-stages") lets VPD rise instead and adds
extreme soil dryness at Stage 8. VARIANT sets which aggregation is read, the condition
labels above the bars and the figure number in the output name.

Reads:
    40_aggregation/<FLUX>/conditional/<VARIANT>/<SITE_SUBSET>/44_SHAPVALUES-conditional_AggregatedAcrossScenarios_<FLUX>.parquet

Writes, both into the base plot folder:
    53_FIG-3_SankeyPlotStages_<FLUX>.png | _DATA.csv          (VARIANT = "")
    53_SUPPFIG-3_SankeyPlotStages_<FLUX>.png | _DATA.csv      (VARIANT = "mirrored-stages")
"""
from pathlib import Path

import diive as dv
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import src.files as files
import src.plot as plot
import src.stages as stages
from src.paths import load_settings

# Open the figure in a window after saving. False by default so a script can run
# unattended: matplotlib picks the interactive TkAgg backend here, and plt.show()
# then blocks until the window is closed by hand.
SHOW_PLOT = False

# ==========================================
# SETTINGS
# ==========================================
FLUX = 'NEP_ZSCORE'

# Run variant. An empty string reads the results of the main analysis and
# writes to the baseline plot folder. Any other value reads the matching variant
# folder and writes the figures next to it, so a sensitivity run cannot overwrite a
# figure of the main analysis. The aggregation must have run with the same value.
VARIANT = ""
# Site subset. An empty string reads the aggregation over every site.
# "deeper-only" reads the run restricted to the 128 sites whose soil water comes
# from below layer 1, and writes the figures next to it. The value has to match
# the one the aggregation ran with.
SITE_SUBSET = ""
# The mirrored-stages aggregation is the only variant with its own stage sequence, so it
# also gets its own condition labels and its own figure number.
STAGE_SEQUENCE = 'mirrored' if VARIANT == 'mirrored-stages' else 'published'
FIGURE_TOKEN = 'SUPPFIG-3' if STAGE_SEQUENCE == 'mirrored' else 'FIG-3'
# The mirrored figure is a numbered display item with its own token, so it is written
# next to Fig. 3 and not into the variant subfolder; the token keeps the two apart.
PLOT_SUBFOLDER = '' if STAGE_SEQUENCE == 'mirrored' else VARIANT
IGBP_CLASSES = ['ENF', 'DBF', 'MF', 'EBF']
STAGE_ORDER = [1, 2, 3, 4, 5, 6, 7, 8]
STAGE_LABELS = [f"Stage {sl}" for sl in STAGE_ORDER]

# Variables
VARS = ['SWIN_ZSCORE', 'TA_ZSCORE', 'SWC_ZSCORE', 'VPD_ZSCORE']

# Short name of the flux, used in the y-axis label so a figure says which flux it shows.
BEAUTIFY = {'NEP_ZSCORE': 'NEP', 'GPP_ZSCORE': 'GPP',
            'RECO_ZSCORE': 'RECO', 'ET_ZSCORE': 'ET'}
FLUX_LABEL = BEAUTIFY[FLUX]

VAR_LABELS = {
    'VPD_ZSCORE': 'VPD effect',
    'TA_ZSCORE': 'TA effect',
    'SWC_ZSCORE': 'SM effect',
    'SWIN_ZSCORE': 'SW effect'
    # 'VPD_ZSCORE': 'Vapor pressure deficit effect',
    # 'TA_ZSCORE': 'Air temperature effect',
    # 'SWC_ZSCORE': 'Soil moisture effect',
    # 'SWIN_ZSCORE': 'Radiation effect'
}

IGBP_NAMES = {
    'ENF': 'ENF',  # 'Evergreen needleleaf forests',
    'DBF': 'DBF',  # 'Deciduous broadleaf forests',
    'MF': 'MF',  # 'Mixed forests',
    'EBF': 'EBF'  # 'Evergreen broadleaf forests'
}

# Column suffixes
SHAP_SUFFIX_AVG = '_SHAPVALS_OVR_AVG'
SHAP_SUFFIX_SD = '_SHAPVALS_OVR_SD'  # within-site SD, for total_sd in the data file

PALETTE = {
    'VPD_ZSCORE': '#D55E00',
    'TA_ZSCORE': '#CC79A7',
    'SWC_ZSCORE': '#009E73',
    'SWIN_ZSCORE': '#E69F00'
}
BLUE = '#0072B2'

AX_LABELS_FONTSIZE = 12

# Paths
settings = load_settings()
shap_type = 'conditional'
results_outdir = Path(settings['DIR_DATA_OUT_SHAP_ANALYSIS_AGG']) / FLUX / shap_type / VARIANT / SITE_SUBSET
filepath = Path(results_outdir) / f"44_SHAPVALUES-{shap_type}_AggregatedAcrossScenarios_{FLUX}.parquet"

# ==========================================
# EXECUTION
# ==========================================

# Data
print("Loading data...")
shapvals_df = dv.load_parquet(filepath, sanitize_timestamp=False, output_middle_timestamp=False)
df_main = shapvals_df.copy()

# Select required IGBPs and stages (scenarios)
df_global = df_main[df_main['IGBP'].isin(IGBP_CLASSES)]
df_global = df_global[df_global['SCENARIO'].isin(STAGE_ORDER)]

# ------------------------
# CALCULATE STAGE (SCENARIO) STATS
# ------------------------
print("Calculating stage stats...")

# Global
# Calculate stage (scenario) stats across all sites
stage_stats = stages.calculate_stage_stats(
    df_input=df_global, igbp='global', stage_order=STAGE_ORDER, vars=VARS,
    shap_suffix_avg=SHAP_SUFFIX_AVG, shap_suffix_sd=SHAP_SUFFIX_SD)

# IGBPs
# Calculate stage (scenario) stats for each IGBP
for i, igbp in enumerate(IGBP_CLASSES):
    df_igbp = df_global[df_global['IGBP'] == igbp]
    igbp_data = stages.calculate_stage_stats(
        df_input=df_igbp, igbp=igbp, stage_order=STAGE_ORDER, vars=VARS,
        shap_suffix_avg=SHAP_SUFFIX_AVG, shap_suffix_sd=SHAP_SUFFIX_SD)
    stage_stats = pd.concat([stage_stats, igbp_data], axis=0)

# Get limits for y-axis scaling, same for all plots
GRAND_Y_MIN, GRAND_Y_MAX = plot.get_panel_limits(df=stage_stats)
FIXED_YLIM_MAIN = (GRAND_Y_MIN * 1.03, GRAND_Y_MAX * 1.55)
# More headroom in the small panels keeps the site counts clear of the first net label.
FIXED_YLIM_SUB = (GRAND_Y_MIN * 1.05, GRAND_Y_MAX * 1.6)

# ------
# FIGURE
# ------

# Figure settings
# Canvas scale. At 1.07 the 12 pt text prints at about 6.6 pt when the figure is reduced to
# the 180 mm double-column width (at 1.3 it was below 6 pt).
gain = 1.07
fig = plt.figure(figsize=(12 * gain, 9 * gain), dpi=150)
outer_gs = gridspec.GridSpec(2, 1, height_ratios=[3, 1], width_ratios=[1], hspace=0.05)
gs_top = gridspec.GridSpecFromSubplotSpec(1, 1, subplot_spec=outer_gs[0])
gs_bottom = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer_gs[1], wspace=0.15)

# Panel settings
panels_data = []

# Global
_data = stage_stats.loc[stage_stats['igbp'] == 'global'].copy()
panels_data.append({'data': _data, 'title': "a | All sites",
                    'is_small': False, 'gs': gs_top[0], 'show_stage_labels': True})

# IGBP
for i, igbp in enumerate(IGBP_CLASSES):
    row, col = 0, i
    letter = chr(98 + i)
    show_stage_lables = True if row == 1 else False
    _data = stage_stats.loc[stage_stats['igbp'] == igbp].copy()
    panels_data.append({'data': _data, 'title': f"{letter} | {IGBP_NAMES[igbp]}",
                        'is_small': True, 'gs': gs_bottom[row, col], 'show_stage_labels': show_stage_lables})

# -----------
# DRAW PANELS
# -----------
first_ax = None
print("Drawing panels...")
for pix, p in enumerate(panels_data):
    ax = fig.add_subplot(p['gs'])
    if pix == 0:
        first_ax = ax  # Store first ax b/c I want the legend here
    fixedy = FIXED_YLIM_MAIN if not p['is_small'] else FIXED_YLIM_SUB

    # Draw panel
    plot.draw_panel(ax=ax, df=p['data'], title=p['title'], fixed_ylim=fixedy, is_small=p['is_small'],
                    show_stage_labels=p['show_stage_labels'], vars=VARS, palette=PALETTE,
                    stage_ids=STAGE_ORDER, stage_labels=STAGE_LABELS, shap_suffix_avg=SHAP_SUFFIX_AVG,
                    fontsize=AX_LABELS_FONTSIZE, stage_conditions=plot.STAGE_CONDITIONS[STAGE_SEQUENCE])

    if not p['is_small']:
        color_limzone = '#d6604d'
        color_facilzone = '#4393c3'
        ax.text(x=-1.2, y=0.04, s='Stimulation', fontweight='bold', zorder=99, style='italic',
                fontsize=AX_LABELS_FONTSIZE * 1.2, color=color_facilzone, ha='center', va='bottom')
        ax.text(x=-1.2, y=-0.04, s='Suppression', fontweight='bold', zorder=99, style='italic',
                fontsize=AX_LABELS_FONTSIZE * 1.2, color=color_limzone, ha='center', va='top')

        # Draw up and down area arrows
        # Define vertices
        vertices_up = [(-0.6, 0), (-0.6, 0.15), (-1.2, 0.25), (-1.8, 0.15), (-1.8, 0), (-0.5, 0)]
        vertices_down = [(-0.6, 0), (-0.6, -0.15), (-1.2, -0.25), (-1.8, -0.15), (-1.8, 0), (-0.5, 0)]
        # Add arrows
        plot.add_gradient_arrow(ax=ax, vertices=vertices_up, color_main=color_facilzone, direction='up')  # blue
        plot.add_gradient_arrow(ax=ax, vertices=vertices_down, color_main=color_limzone, direction='down')  # red

        # Y-axis label for the entire figure
        ax.text(-2.2, 0, rf'Effect on daytime {FLUX_LABEL} ($\sigma$)', va='center', ha='center',
                rotation='vertical', fontsize=AX_LABELS_FONTSIZE + 2, fontweight='bold')

# Legend
legend_elements = [Patch(facecolor=c, label=l) for l, c in zip(VAR_LABELS.values(), PALETTE.values())]
# noinspection PyTypeChecker
legend_elements.append(Line2D([0], [0], color='none', marker='D', markerfacecolor='white',
                              markeredgecolor='black', markeredgewidth=2, markersize=10,
                              label=r'Net effect ($\sigma$)'))
# noinspection PyTypeChecker
legend_elements.append(Line2D([0], [0], color='black', marker='|', markeredgewidth=2, markersize=10, lw=0,
                              label=r'Standard error of the mean ($\sigma$)'))

first_ax.legend(handles=legend_elements, loc='lower left', ncol=3,
                bbox_to_anchor=(0.15, 0.14), frameon=False, fontsize=AX_LABELS_FONTSIZE)

# Adjust
plt.subplots_adjust(left=0.035, right=0.975, top=0.95, bottom=0.02)

# Save fig
dir_out = Path(settings['DIR_PLOTS_OUT']) / FLUX / shap_type / PLOT_SUBFOLDER / SITE_SUBSET
dir_out.mkdir(parents=True, exist_ok=True)
outfilepath = dir_out / f'53_{FIGURE_TOKEN}_SankeyPlotStages_{FLUX}.png'
print(f"Saved to {outfilepath}")
plt.savefig(outfilepath, bbox_inches='tight', dpi=300)

# Save panels data
stage_stats.to_csv(dir_out / f"53_{FIGURE_TOKEN}_SankeyPlotStages_{FLUX}_DATA.csv", index=False)

if SHOW_PLOT:

    plt.show()