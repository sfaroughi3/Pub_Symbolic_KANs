"""Symbolic--KAN: Kolmogorov-Arnold Networks with Discrete Symbolic Structure  
   for Interpretable Learning

DEVELOPED AT:  
    Department of Chemical Engineering  
    University of Utah, Salt Lake City  
    Utah 84112, USA  

ORIGINAL AUTHOR:  
    Prof. Salah A. Faroughi  

CODE MODIFICATIONS AND IMPROVEMENTS:  
    Dr. Farinaz Mostajeran  


MIT License

Copyright (c) 2024 Prof. Salah A. Faroughi  


Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""



# -----------------------------------------------------------
# -----------------------------------------------------------

from symKanTraining import train_regression_onehot

import os, math, time, json, csv
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
# import csv

# Import required utils to construct a symbolic KAN model

from symKanClass import *
from visUtil import *
from genDataUtil import *
from primitiveUtil import *


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


matplotlib.rcParams['text.usetex'] = False



# set the proper lib
lib_is =("sin","cos","exp","x","x2","const", "sinh", "cosh")

EXPERIMENTS = {
    
    "E16-12": dict(hidden_units=6, edges_per_unit=3, num_blocks=3, lib=lib_is, 
                   n_colloc_pde=1000, n_measu_data=0, n_bc=0, seed = 12),
    
    # "E16-22": dict(hidden_units=6, edges_per_unit=3, num_blocks=3, lib=lib_is, 
    #                n_colloc_pde=1000, n_measu_data=0, n_bc=0, seed = 22),
    
    # "E16-32": dict(hidden_units=6, edges_per_unit=3, num_blocks=3, lib=lib_is, 
    #                n_colloc_pde=1000, n_measu_data=0, n_bc=0, seed = 32),
    
    # "E16-42": dict(hidden_units=6, edges_per_unit=3, num_blocks=3, lib=lib_is, 
    #                n_colloc_pde=1000, n_measu_data=0, n_bc=0, seed = 42),
    
    # "E16-52": dict(hidden_units=6, edges_per_unit=3, num_blocks=3, lib=lib_is, 
    #                n_colloc_pde=1000, n_measu_data=0, n_bc=0, seed = 52),
    
    # "E16-62": dict(hidden_units=6, edges_per_unit=3, num_blocks=3, lib=lib_is, 
    #                n_colloc_pde=1000, n_measu_data=0, n_bc=0, seed = 62),

}


# ==========================================================
# Main
# ==========================================================
if __name__ == "__main__":

    BASE_DIR = "NonLocal_VS10_NoScale_10"
    os.makedirs(BASE_DIR, exist_ok=True)
    
    out_csv = os.path.join(BASE_DIR, "all_experiments_RelErr_seed_10.csv")
    all_results = []

    if_pde_problem = True
    problem_dimension = 1
    use_inverse_params = False
    num_inverse_params = 0

    for exp_name, exp_cfg in EXPERIMENTS.items():
        
        # ensure these variables exist even if training crashes early
        model = None
        All_rel_err = None
        data = None

        try:
            
            
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            RUN_DIR = os.path.join(
                BASE_DIR,
                f"{exp_name}_symKAN_{ts}"
            )
            os.makedirs(RUN_DIR, exist_ok=True)

            LOG_PATH = os.path.join(RUN_DIR, "train.log")
            set_log_path(LOG_PATH)
            set_log_path_data(LOG_PATH)
            set_log_path_symKAN(LOG_PATH)

            log_print("="*70)
            log_print(f"Starting experiment {exp_name}")
            log_print(json.dumps(exp_cfg, indent=2))
            log_print("="*70)

            model, All_rel_err, data = train_regression_onehot(
                in_dim           = problem_dimension,
                RUN_DIR  = RUN_DIR,
                # ----------------used for regression cases only ----------------
                n_train=556, n_val=512, x_range=(0.0, 5.0), noise_std=0.0,
                
                # ---------------- core ----------------
                
                hidden_units     = exp_cfg["hidden_units"],
                edges_per_unit   = exp_cfg["edges_per_unit"],
                num_blocks       = exp_cfg["num_blocks"],
                lib              = exp_cfg["lib"],

                # ---------------- training ----------------
                epochs=10800, 
                lr=5e-3, 
                weight_decay=0, 
                adam_epochs=10500, 
                lbfgs_steps=500,
                
                # ---------------- selection ----------------
                sel_w_start=0.0, sel_w_end=5e-1, entropy_weight=0.9, nms_weight=0.9,
                sel_start_frac=0.5, # when edge/gate selection/kill starts in both ADAM itrs.
                tau_start=4.0, tau_end=0.2, drop_tau_to=0.1,
                use_lbfgs=True,
                Middle_LBFGS_harden=False, # False means it hardens right at the begining of LBFGS
                train_proj_b=True,         # internal b (default True)
                train_prim_beta=False,      # enable primitive β
                train_prim_bias=True,      # keep primitive output bias off/on  --> big B
                train_readout_bias=False,  # keep readout bias off/on
                use_unit_gates=False,      # kills some of the units
                freeze_edges_for_lbfgs=True,    # or False when you don't want edge masks
                seed             = exp_cfg["seed"],
                
                # ---------------- PDE ----------------
                if_pde_problem   = if_pde_problem,
                n_colloc_pde     = exp_cfg["n_colloc_pde"],
                n_bc_pde         = exp_cfg["n_bc"],
                n_ic_pde         = 1,
                w_pde            = 1.0,
                w_bc             = 1.0,  #### memory loss 
                w_data           = 1.0,
                w_ic             = 1.0,

                # ---------------- inverse ----------------
                use_inverse_params = use_inverse_params,
                num_inverse_params = num_inverse_params,
                inverse_init       = 0.1,
                n_measu_data       = exp_cfg["n_measu_data"],
            )

            # ---- Post-training only if model exists ----
            if model is not None:
                torch.save(model.state_dict(), os.path.join(RUN_DIR, "model_final.pt"))

            if data is not None:
                Xtr, Ytr, Xval, Yval, Xtr_raw, Xval_raw, Xmeas_raw, Ymeas = data
                plot_loss_history(os.path.join(RUN_DIR, "loss_history.csv"))

                plot_fit_and_residual_with_extrap(
                    Xtr, Ytr,
                    Xval, Yval,
                    Xtr_raw, Xval_raw,
                    Xmeas_raw, Ymeas,
                    model,
                    path_prefix=os.path.join(RUN_DIR, "reg2"),
                    extrap_frac=0.4,
                    n_extrap=200,
                    if_pde_problem=if_pde_problem
                )

                plot_gate_bars(model, RUN_DIR, top_units=24)
                post_training_analysis(model, Xval, Yval, RUN_DIR)
                save_symbolic_equation(model, RUN_DIR, var="x")

                viz = KANVisualizer()
                viz.draw(model, out_path=os.path.join(RUN_DIR, "architecture.png"))
            
            rel_err, Drel_err = All_rel_err

            log_print(f"Finished experiment {exp_name}")
            log_print("="*70)

        except Exception as e:
            # print(f"[ERROR] Experiment={exp_name}, seed={seed} failed:\n{e}")
            print(f"[ERROR] Experiment={exp_name} failed:\n{e}")
            rel_err = float("nan")
            Drel_err = float("nan")

        finally:
            # -------- record result --------
            all_results.append({
                "experiment": exp_name,
                "seed": exp_cfg["seed"],
                ##-------------------------------------------
                "hidden_units"   : exp_cfg["hidden_units"],
                "edges_per_unit" : exp_cfg["edges_per_unit"],
                "num_blocks"     : exp_cfg["num_blocks"],
                # "NOISE_STD"     : exp_cfg["NOISE_STD"],
                "n_colloc_pde"   : exp_cfg["n_colloc_pde"],
                ##-------------------------------------------
                "rel_err": rel_err,
                "Drel_err": Drel_err,
            })

            pd.DataFrame(all_results).to_csv(out_csv, index=False)

            # cleanup
            try:
                del model
            except:
                pass
            torch.cuda.empty_cache()

        
        

        