#pip install git+https://github.com/theislab/cpa

import cpa
from matplotlib import pyplot as plt
import numpy as np
import scanpy as sc
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from collections import defaultdict
from tqdm import tqdm

from models.metrics.edist import energy_distance
from models.metrics.wasserstein import wasserstein_distance


print("Reading data")
data_path = 'data/norman19/norman19_processed_with_degs.h5ad' 
# data_path = '/cluster/work/boeva/virtual_cell_reasoning/data/norman19/norman19_processed.h5ad'
adata = sc.read(data_path)
# adata_with_degs = adata.copy()


# take raw counts instead of normalised counts
adata.X = adata.layers['counts'].copy()

cpa.CPA.setup_anndata(adata,
                      perturbation_key='perturbation',
                      control_group='control',
                    #   categorical_covariate_keys=['cell_type'], # just 1 category in this dataset
                      is_count_data=True,
                      max_comb_len=2,
                     )

# model params 
model_params = {
    "n_latent": 32,
    "recon_loss": "nb",
    "doser_type": "linear",
    "n_hidden_encoder": 256,
    "n_layers_encoder": 4,
    "n_hidden_decoder": 256,
    "n_layers_decoder": 2,
    "use_batch_norm_encoder": True,
    "use_layer_norm_encoder": False,
    "use_batch_norm_decoder": False,
    "use_layer_norm_decoder": False,
    "dropout_rate_encoder": 0.2,
    "dropout_rate_decoder": 0.0,
    "variational": False,
    "seed": 8206,
}

trainer_params = {
    "n_epochs_kl_warmup": None,
    "n_epochs_adv_warmup": 50,
    "n_epochs_mixup_warmup": 10,
    "n_epochs_pretrain_ae": 10,
    "mixup_alpha": 0.1,
    "lr": 0.0001,
    "wd": 3.2170178270865573e-06,
    "adv_steps": 3,
    "reg_adv": 10.0,
    "pen_adv": 20.0,
    "adv_lr": 0.0001,
    "adv_wd": 7.051355554517135e-06,
    "n_layers_adv": 2,
    "n_hidden_adv": 128,
    "use_batch_norm_adv": True,
    "use_layer_norm_adv": False,
    "dropout_rate_adv": 0.3,
    "step_size_lr": 25,
    "do_clip_grad": False,
    "adv_loss": "cce",
    "gradient_clip_value": 5.0,
}


# train, valid and test(ood) split
adata.obs['split'] = np.random.choice(['train', 'valid'], size=adata.n_obs, p=[0.85, 0.15])
adata.obs.loc[adata.obs['perturbation'].isin(['DUSP9+ETS2', 'CBL+CNN1']), 'split'] = 'ood'
print(adata.obs['split'].value_counts())

# # Calculate DEGs using training data only
# adata.uns['rank_genes_groups_cov'] = {}
# for condition in adata.obs['perturbation'].unique():
#     if condition == 'control' or adata.obs[
#         (adata.obs['perturbation'] == condition) &
#         (adata.obs['split'] == 'train')
#     ].empty:
#         continue

#     train = adata[
#         (adata.obs['split'] == 'train') &
#         (adata.obs['perturbation'].isin(['control', condition]))
#     ].copy()

#     sc.pp.normalize_total(train, target_sum=1e4)
#     sc.pp.log1p(train)

#     sc.tl.rank_genes_groups(
#         train,
#         groupby='perturbation',
#         groups=[condition],
#         reference='control',
#         method='wilcoxon'
#     )

#     adata.uns['rank_genes_groups_cov'][f'{condition}'] = (
#         sc.get.rank_genes_groups_df(train, group=condition)['names'].values
#     )
# # save degs on original dataset and then save it, so that we never recompute them.
# adata_with_degs.uns['rank_genes_groups_cov'] = adata.uns['rank_genes_groups_cov']
# adata_with_degs.write_h5ad(
#     'data/norman19/norman19_processed_with_degs.h5ad'
# )


# create model
model = cpa.CPA(adata=adata, 
                split_key='split',
                train_split='train',
                valid_split='valid',
                test_split='ood',
                **model_params,
               )
# train
print("Start training")
model.train(max_epochs=2000,
            use_gpu=True, 
            batch_size=2048,
            plan_kwargs=trainer_params,
            early_stopping_patience=5,
            check_val_every_n_epoch=5,
            save_path='models/cpa/saved/norman19/',
           )

# cpa.pl.plot_history(model)


print("\n\n\nLatent Space visualtionss")
# model = cpa.CPA.load(dir_path='models/cpa/saved/norman19/',
#                      adata=adata,
#                      use_gpu=True)

latent_outputs = model.get_latent_representation(adata, batch_size=2048)

# no clustering on basal state
sc.pp.neighbors(latent_outputs['latent_basal'], 
                method='umap',
                transformer='sklearn'
                )
sc.tl.umap(latent_outputs['latent_basal'])

groups = list(np.unique(adata[adata.obs['split'] == 'ood'].obs['perturbation'].values))
print(len(groups))

sc.pl.umap(latent_outputs['latent_basal'], 
           color='perturbation', 
           groups=groups,
           palette=sc.pl.palettes.godsnot_102,
           frameon=False,
           show=False,
           save="models/cpa/latent-basal-by-pert.png")

# clustering after adding cell state
sc.pp.neighbors(latent_outputs['latent_after'], method='umap', transformer='sklearn')
sc.tl.umap(latent_outputs['latent_after'])

sc.pl.umap(latent_outputs['latent_after'], 
           color='perturbation', 
           groups=groups,
           palette=sc.pl.palettes.godsnot_102,
           frameon=False,
           show=False,
           save="latent-after-by-pert.png")


print("\n\n\nEvaluation")
adata.layers['X_true'] = adata.X.copy()
ctrl_adata = adata[adata.obs['perturbation'] == 'control'].copy()
# sample with replacement
adata.X = ctrl_adata.X[np.random.choice(ctrl_adata.n_obs, size=adata.n_obs, replace=True), :]

print("Predict")
model.predict(adata, batch_size=2048)

adata.layers['CPA_pred'] = adata.obsm['CPA_pred'].copy()
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

sc.pp.normalize_total(adata, target_sum=1e4, layer='CPA_pred')
sc.pp.log1p(adata, layer='CPA_pred')
print(adata.X.max())
print(adata.layers['CPA_pred'].max())



n_top_degs = [10, 20, 50, None] # None means all genes

results = defaultdict(list)
ctrl_adata = adata[adata.obs['perturbation'] == 'control'].copy()
for condition in tqdm(adata.obs['perturbation'].unique()):
    # if condition not in ('DUSP9+ETS2', 'CBL+CNN1'):
    #             continue
    if condition != 'control':
        cond_adata = adata[adata.obs['perturbation'] == condition].copy()

        deg_cat = f'{condition}'
        deg_list = adata.uns['rank_genes_groups_cov'][deg_cat]
        
        x_true = cond_adata.layers['counts'].toarray()
        x_pred = cond_adata.obsm['CPA_pred']
        x_ctrl = ctrl_adata.layers['counts'].toarray()

        for n_top_deg in n_top_degs:
            if n_top_deg is not None:
                degs = np.where(np.isin(adata.var_names, deg_list[:n_top_deg]))[0]
            else:
                degs = np.arange(adata.n_vars)
                n_top_deg = 'all'

                
            x_true_deg = x_true[:, degs]
            x_pred_deg = x_pred[:, degs]
            x_ctrl_deg = x_ctrl[:, degs]
        
            # maan based metrics
            r2_mean_deg = r2_score(x_true_deg.mean(0), x_pred_deg.mean(0))
            r2_mean_lfc_deg = r2_score(x_true_deg.mean(0) - x_ctrl_deg.mean(0), x_pred_deg.mean(0) - x_ctrl_deg.mean(0))
            print("Done mean")

            # Population-level energy distances
            energy_ctrl_real = energy_distance(x_ctrl_deg, x_true_deg)
            energy_ctrl_pred = energy_distance(x_ctrl_deg, x_pred_deg)
            energy_real_pred = energy_distance(x_true_deg, x_pred_deg)
            print("Done energy")
            
            results['condition'].append(condition)
            results['n_top_deg'].append(n_top_deg)
            results['r2_mean_deg'].append(r2_mean_deg)
            results['r2_mean_lfc_deg'].append(r2_mean_lfc_deg)

            results['energy_ctrl_real'].append(energy_ctrl_real)
            results['energy_ctrl_pred'].append(energy_ctrl_pred)
            results['energy_real_pred'].append(energy_real_pred)
            

            # results['wasserstein_ctrl_real'].append(
            #     wasserstein_distance(x_ctrl_deg, x_true_deg)
            # )
            # results['wasserstein_ctrl_pred'].append(
            #     wasserstein_distance(x_ctrl_deg, x_pred_deg)
            # )
            # results['wasserstein_real_pred'].append(
            #     wasserstein_distance(x_true_deg, x_pred_deg)
            # )

df = pd.DataFrame(results)

df.to_csv('models/cpa/results_normal19.csv')
print(df[df['condition'].isin(['DUSP9+ETS2', 'CBL+CNN1'])])