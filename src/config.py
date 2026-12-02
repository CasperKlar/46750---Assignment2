import matplotlib.pyplot as plt


END_OF_DAY_CHARGE = 2 #0.5 * d.battery_capacity_kWh  # Example: 50% reserve

#plot formatting
def plot_fonts():
    "plot parameters"
    plt.rcParams.update({
        'font.size': 14,          # General text
        'axes.titlesize': 20,     # Plot title
        'axes.labelsize': 16,     # Axis labels
        'xtick.labelsize': 16,    # X-axis tick labels
        'ytick.labelsize': 16,    # Y-axis tick labels
        'legend.fontsize': 13     # Legend
        })

MODEL_R_COLOR = "blue"
MODEL_I_COLOR = "orange"
MODEL_C_COLOR = "green"

#Q1 sensititvity specifics
SENSITIVITY_Q1 = False
SENSITIVITY_Q1_BETA = "Q1_S_beta_0.45" #this is only for naming results, manually changed in JSON file 
SENSITIVITY_Q1_BETA_PAIR = ("Q1_S_beta_0.75", "Q1_S_beta_1.0")   # (a, b) -> plot shows b - a

#Q3 
SEED_IN, SEED_OUT = 1, 2 # two different seeds, so the in-sample and out-of-sample sets are independent.
CVAR_WEIGHT = 0.5
CVAR_ALPHA = 0.2



# ============================================================
# SETTINGS for Q3 sensitivity analysis
# ============================================================



# Investigation 1: Scenario count
N_VALUES = [2, 3, 4, 5, 10]
TIME_LIMIT_SCENARIO = 300

# Investigation 2: Risk aversion
N_RISK = 3
WEIGHTS = [0, .25, .5, .75, 1]
TIME_LIMIT_RISK = 600

# Investigation 3: Chance constraints
N_CHANCE = 3
EPSILONS = [0, 1/3, 2/3, 1]
TIME_LIMIT_CHANCE = 5400

# Common settings
ALPHA = .2
SEED_IN_sens, SEED_OUT_sens = 42, 43
EVAL_LIMIT = 5
MIP_GAP = 0.02
TOL = 1e-5