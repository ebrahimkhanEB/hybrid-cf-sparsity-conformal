# =============================================================================
#  HYPERPARAMETER TUNING for the base models (User-KNN, Item-KNN, SVD++), MovieLens 100K
#
#  Grid search with 3-fold cross-validation on the 80% training split of the first split
#  (seed 42); the 20% test split is not used. The SVD++ search (1,200 configurations) is
#  checkpointed and can be resumed: the best configuration is always taken from ALL saved results.
#  Data:  <BASE_DIR>/ml-100k/u.data and u.item   (BASE_DIR: environment variable CG_BASE_DIR,
#         default ./cg_data next to this script).  Checkpoints: <BASE_DIR>/ml-100k/checkpoints.
#  The selected values are the ones set in the HP dictionary of run_experiments.py.
# =============================================================================
from surprise import Dataset, Reader, KNNBaseline, SVDpp, Prediction
from surprise.model_selection import GridSearchCV, KFold
from surprise import accuracy
from surprise.accuracy import mae
import pandas as pd
import numpy as np
import os
from collections import defaultdict
import pickle
import time
from datetime import datetime

# Folder with the data: <BASE_DIR>/ml-100k/u.data (set CG_BASE_DIR, default ./cg_data next to this script)
try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
BASE_DIR = os.environ.get("CG_BASE_DIR", os.path.join(_HERE, "cg_data"))

# ====================== CHECKPOINTING SETUP ======================
CHECKPOINT_DIR = os.path.join(BASE_DIR, "ml-100k", "checkpoints")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# === VERSION CONTROL ===
SUFFIX = "_v2"   # Change this to _v3, _final etc. when you update

def save_object(obj, filename):
    path = os.path.join(CHECKPOINT_DIR, filename + SUFFIX)
    with open(path, 'wb') as f:
        pickle.dump(obj, f)
    print(f"✅ Saved: {filename + SUFFIX}")

def load_object(filename):
    path = os.path.join(CHECKPOINT_DIR, filename + SUFFIX)
    if os.path.exists(path):
        with open(path, 'rb') as f:
            print(f"✅ Loaded from checkpoint: {filename + SUFFIX}")
            return pickle.load(f)
    return None

def delete_object(filename):
    path = os.path.join(CHECKPOINT_DIR, filename + SUFFIX)
    if os.path.exists(path):
        os.remove(path)
        print(f"🗑️ Deleted stale cache: {filename + SUFFIX}")

def save_cv_results(gs, filename):
    path = os.path.join(CHECKPOINT_DIR, filename + SUFFIX)
    with open(path, 'wb') as f:
        pickle.dump(gs.cv_results, f)
    print(f"✅ Saved CV results: {filename + SUFFIX}")

def load_cv_results(filename):
    path = os.path.join(CHECKPOINT_DIR, filename + SUFFIX)
    if os.path.exists(path):
        with open(path, 'rb') as f:
            print(f"✅ Loaded CV results: {filename + SUFFIX}")
            return pickle.load(f)
    return None

# ===========================================================
#         CUSTOM SVD++ TRAINER WITH PROGRESS CHECKPOINTING
# ===========================================================

def train_svd_with_checkpoints(data, param_grid, checkpoint_interval=5):
    """
    Train SVD++ with manual checkpointing every N models.
    This allows resuming from where you left off if interrupted.
    """
    print("\n" + "="*80)
    print("SVD++ TRAINING WITH PROGRESS CHECKPOINTING")
    print("="*80)

    # Get all parameter combinations
    param_combinations = []
    for n_factors in param_grid['n_factors']:
        for n_epochs in param_grid['n_epochs']:
            for lr_all in param_grid['lr_all']:
                for reg_all in param_grid['reg_all']:
                    param_combinations.append({
                        'n_factors': n_factors,
                        'n_epochs': n_epochs,
                        'lr_all': lr_all,
                        'reg_all': reg_all
                    })

    total_models = len(param_combinations)
    print(f"📊 Total models to train: {total_models:,}")
    print(f"💾 Checkpoint interval: Every {checkpoint_interval} models")
    print(f"📁 Checkpoints will be saved to: {CHECKPOINT_DIR}")

    # Checkpoint file for progress
    progress_file = os.path.join(CHECKPOINT_DIR, "svd_progress" + SUFFIX)

    # Try to load previous progress
    start_idx = 0
    results = []
    best_so_far = None

    if os.path.exists(progress_file):
        try:
            with open(progress_file, 'rb') as f:
                checkpoint = pickle.load(f)
                start_idx = checkpoint['last_completed_idx'] + 1
                results = checkpoint['results']
                # FIX: derive the best from ALL saved results
                best_so_far = min(results, key=lambda x: x['rmse']) if results else None

                if start_idx < total_models:
                    print(f"\n✅ LOADED CHECKPOINT! Resuming from model {start_idx + 1:,}/{total_models:,}")
                    print(f"   ⏱️  Already completed: {start_idx:,} models")
                    if best_so_far:
                        print(f"   🏆 Best RMSE so far: {best_so_far['rmse']:.4f}")
                else:
                    print(f"\n✅ ALL MODELS ALREADY COMPLETED! ({total_models:,} models)")
                    # Get the best result
                    best_result = min(results, key=lambda x: x['rmse'])
                    best_algo = SVDpp(**best_result['params'])
                    best_algo.fit(data.build_full_trainset())
                    save_object(results, "svd_full_results")
                    return best_algo, best_result, results

        except Exception as e:
            print(f"⚠️ Error loading checkpoint: {e}")
            print("Starting fresh...")
            start_idx = 0
            results = []
            best_so_far = None

    if start_idx == 0:
        print("\n🚀 Starting fresh SVD++ training...")
    else:
        print(f"\n🔄 Resuming training from model {start_idx + 1:,}/{total_models:,}")

    # Use the data object directly with KFold
    kf = KFold(n_splits=3, random_state=42, shuffle=True)

    # FIX: track best model, restored from the checkpoint when resuming
    best_rmse = best_so_far['rmse'] if best_so_far else float('inf')
    best_params = best_so_far['params'] if best_so_far else None

    # Training loop with checkpointing
    start_time = time.time()

    for idx in range(start_idx, total_models):
        params = param_combinations[idx]

        # Progress display
        elapsed = time.time() - start_time
        if idx > start_idx:
            avg_time_per_model = elapsed / (idx - start_idx)
            remaining = (total_models - idx) * avg_time_per_model
            eta = datetime.fromtimestamp(time.time() + remaining).strftime('%H:%M:%S')
        else:
            eta = "Calculating..."

        print(f"\n📊 Model {idx+1:,}/{total_models:,} | ETA: {eta}")
        print(f"   Parameters: n_factors={params['n_factors']}, n_epochs={params['n_epochs']}, "
              f"lr={params['lr_all']}, reg={params['reg_all']}")

        # Create model
        algo = SVDpp(
            n_factors=params['n_factors'],
            n_epochs=params['n_epochs'],
            lr_all=params['lr_all'],
            reg_all=params['reg_all'],
            verbose=False
        )

        # Cross-validation using the data object
        fold_rmse = []
        fold_mae = []
        fold_start = time.time()

        for fold_idx, (trainset_fold, testset_fold) in enumerate(kf.split(data), 1):
            print(f"   🔄 Fold {fold_idx}/3...", end="")
            algo.fit(trainset_fold)
            predictions = algo.test(testset_fold)
            rmse = accuracy.rmse(predictions, verbose=False)
            mae_val = accuracy.mae(predictions, verbose=False)
            fold_rmse.append(rmse)
            fold_mae.append(mae_val)
            print(f" RMSE={rmse:.4f}, MAE={mae_val:.4f}")

        avg_rmse = np.mean(fold_rmse)
        avg_mae = np.mean(fold_mae)
        fold_time = time.time() - fold_start

        result = {
            'params': params,
            'rmse': avg_rmse,
            'mae': avg_mae,
            'fold_rmse': fold_rmse,
            'fold_mae': fold_mae,
            'time': fold_time
        }
        results.append(result)

        # Track best
        if avg_rmse < best_rmse:
            best_rmse = avg_rmse
            best_params = params
            best_so_far = result
            print(f"   🏆 NEW BEST! RMSE={avg_rmse:.4f}")

        print(f"   ⏱️  Fold time: {fold_time:.1f}s | Avg RMSE: {avg_rmse:.4f}")

        # Save checkpoint every N models
        if (idx + 1) % checkpoint_interval == 0 or (idx + 1) == total_models:
            checkpoint_data = {
                'last_completed_idx': idx,
                'results': results,
                'total_models': total_models,
                'best_so_far': best_so_far,
                'best_params': best_params,
                'best_rmse': best_rmse
            }
            with open(progress_file, 'wb') as f:
                pickle.dump(checkpoint_data, f)

            # Also save current results CSV
            save_results_csv(results, idx + 1)

            elapsed_total = time.time() - start_time
            print(f"\n💾 CHECKPOINT SAVED! ({idx+1:,}/{total_models:,} models)")
            print(f"   ⏱️  Time elapsed: {elapsed_total/60:.1f} minutes")
            print(f"   🏆 Best RMSE so far: {best_rmse:.4f}")

    # Training complete
    total_time = time.time() - start_time
    print("\n" + "="*80)
    print("✅ SVD++ TRAINING COMPLETE!")
    print(f"   ⏱️  Total time: {total_time/60:.1f} minutes")
    print(f"   🏆 Best RMSE: {best_rmse:.4f}")
    print(f"   📊 Best params: {best_params}")
    print("="*80)

    # Save final results
    save_results_csv(results, total_models)

    # Also persist the full results list itself (not just the CSV), so it can
    # be reloaded later purely for reporting/plotting without retraining.
    save_object(results, "svd_full_results")

    # Train final model with best params on full training set
    print("\n🚀 Training final SVD++ model on full dataset...")
    best_algo = SVDpp(
        n_factors=best_params['n_factors'],
        n_epochs=best_params['n_epochs'],
        lr_all=best_params['lr_all'],
        reg_all=best_params['reg_all']
    )
    trainset = data.build_full_trainset()
    best_algo.fit(trainset)

    return best_algo, best_so_far, results

def save_results_csv(results, total_completed):
    """Save results to CSV for easy analysis"""
    try:
        df = pd.DataFrame([{
            'n_factors': r['params']['n_factors'],
            'n_epochs': r['params']['n_epochs'],
            'lr_all': r['params']['lr_all'],
            'reg_all': r['params']['reg_all'],
            'rmse': r['rmse'],
            'mae': r['mae'],
            'fold1_rmse': r['fold_rmse'][0] if len(r['fold_rmse']) > 0 else None,
            'fold2_rmse': r['fold_rmse'][1] if len(r['fold_rmse']) > 1 else None,
            'fold3_rmse': r['fold_rmse'][2] if len(r['fold_rmse']) > 2 else None,
            'fold1_mae': r['fold_mae'][0] if len(r['fold_mae']) > 0 else None,
            'fold2_mae': r['fold_mae'][1] if len(r['fold_mae']) > 1 else None,
            'fold3_mae': r['fold_mae'][2] if len(r['fold_mae']) > 2 else None,
            'time_seconds': r['time']
        } for r in results])

        csv_path = os.path.join(CHECKPOINT_DIR, f"svd_results_{total_completed}{SUFFIX}.csv")
        df.to_csv(csv_path, index=False)
        print(f"📊 Results saved to: {csv_path}")
    except Exception as e:
        print(f"⚠️ Could not save CSV: {e}")

# ===========================================================
#         NEW: OUT-OF-FOLD PREDICTION GENERATOR
#         (used ONLY for tuning hybrid weights on the 80%
#          training set -- the 20% test set is never touched
#          until final evaluation, per the pipeline diagram)
# ===========================================================

def generate_oof_predictions(algo_class, params, data, n_splits=3, random_state=42):
    """
    Runs K-fold CV over `data` (which at this point in the script contains
    ONLY the 80% training split) using the given algorithm class + best
    hyperparameters, and returns predictions for every rating in the
    training set, each produced while that rating was held out of training.

    Using the same n_splits/random_state across user-KNN, item-KNN, and
    SVD++ means all three produce OOF predictions over the exact same
    fold partition, so per-(uid, iid) OOF estimates line up across models
    for the hybrid weight search.
    """
    kf = KFold(n_splits=n_splits, random_state=random_state, shuffle=True)
    oof_preds = []
    for fold_idx, (trainset_fold, testset_fold) in enumerate(kf.split(data), 1):
        print(f"   🔄 OOF fold {fold_idx}/{n_splits}...", end="")
        algo = algo_class(**params)
        algo.fit(trainset_fold)
        preds = algo.test(testset_fold)
        oof_preds.extend(preds)
        fold_rmse = accuracy.rmse(preds, verbose=False)
        print(f" RMSE={fold_rmse:.4f}")
    return oof_preds

def search_hybrid_weights(user_dict, item_dict, svd_dict, common_keys, true_ratings):
    """
    Grid-searches hybrid weights (a, b, g) with a=User, b=Item, g=1-a-b=SVD++,
    minimizing RMSE against `true_ratings` for the given prediction dicts.
    `true_ratings` maps (uid, iid) -> actual rating.

    Rounding a/b to 2 decimals before computing g avoids floating-point
    edge cases from np.arange (e.g. g coming out as -1e-16 instead of 0
    and being incorrectly skipped).
    """
    best_rmse = float('inf')
    best_weights = (0.33, 0.33, 0.34)
    search_results = []

    keys = list(common_keys)
    y_true = np.array([true_ratings[k] for k in keys])
    y_user = np.array([user_dict[k] for k in keys])
    y_item = np.array([item_dict[k] for k in keys])
    y_svd = np.array([svd_dict[k] for k in keys])

    for a in np.round(np.arange(0, 1.01, 0.1), 2):
        for b in np.round(np.arange(0, 1.01, 0.1), 2):
            g = round(1.0 - a - b, 2)
            if g < 0:
                continue
            est = a * y_user + b * y_item + g * y_svd
            rmse_val = float(np.sqrt(np.mean((est - y_true) ** 2)))
            search_results.append({'a': a, 'b': b, 'g': g, 'rmse': rmse_val})
            if rmse_val < best_rmse:
                best_rmse = rmse_val
                best_weights = (a, b, g)

    return best_weights, best_rmse, search_results

# ===========================================================
#                    LOAD DATA
# ===========================================================

DATA_PATH = os.path.join(BASE_DIR, "ml-100k")

ratings = pd.read_csv(os.path.join(DATA_PATH, "u.data"), sep="\t",
                      names=["userId", "movieId", "rating", "timestamp"])

movies = pd.read_csv(os.path.join(DATA_PATH, "u.item"), sep="|", encoding="latin-1", header=None,
                     usecols=[0, 1, 2], names=["movieId", "title", "genres"])

reader = Reader(rating_scale=(1, 5))
data = Dataset.load_from_df(ratings[['userId', 'movieId', 'rating']], reader)

# ---------- OUTER SPLIT (80% / 20%) ----------
raw_ratings = data.raw_ratings
np.random.seed(42)
np.random.shuffle(raw_ratings)
threshold = int(0.8 * len(raw_ratings))

train_raw_ratings = raw_ratings[:threshold]
test_raw_ratings = raw_ratings[threshold:]

data.raw_ratings = train_raw_ratings   # data now only contains the 80% train split
full_trainset = data.build_full_trainset()
final_testset = test_raw_ratings

testset = [(uid, iid, rating) for (uid, iid, rating, _) in final_testset]

# ===========================================================
#                    HYPERPARAMETER GRIDS
# ===========================================================

param_grid_knn_user = {
    'k': [5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90,95,100],
    'min_k': [5,10,15,19,20,25,30],
    'sim_options': {'name': ['pearson_baseline'], 'user_based': [True]}
}

param_grid_knn_item = {
    'k': [5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90,95,100],
    'min_k': [5,10,15,19,20,25,30],
    'sim_options': {'name': ['pearson_baseline'], 'user_based': [False]}
}

param_grid_svd = {
    'n_factors': [20,40,60,80,100,120,140,160,180,183,200,220,240,260,280,300],
    'n_epochs': [20,40,60],
    'lr_all': [0.002, 0.0025, 0.003, 0.0035, 0.004],
    'reg_all': [0.06, 0.08, 0.10, 0.12, 0.14]
}

# ===========================================================
#                    HYPERPARAMETER TUNING
#     (all done via CV on the 80% training set only, as before)
# ===========================================================

# ------------------- User KNN (Fast - Standard GridSearch) -------------------
gs_user = load_object("gs_user")
if gs_user is None:
    print("\n" + "="*80)
    print("Tuning user-based KNN...")
    print("="*80)
    gs_user = GridSearchCV(KNNBaseline, param_grid_knn_user,
                           measures=['rmse', 'mae'],
                           cv=KFold(n_splits=3, random_state=42, shuffle=True),
                           refit=True)
    gs_user.fit(data)
    save_object(gs_user, "gs_user")
    save_cv_results(gs_user, "user_cv_results1")
else:
    print("\n✅ Using loaded User KNN model")

# ------------------- Item KNN (Fast - Standard GridSearch) -------------------
gs_item = load_object("gs_item")
if gs_item is None:
    print("\n" + "="*80)
    print("Tuning item-based KNN...")
    print("="*80)
    gs_item = GridSearchCV(KNNBaseline, param_grid_knn_item,
                           measures=['rmse', 'mae'],
                           cv=KFold(n_splits=3, random_state=42, shuffle=True),
                           refit=True)
    gs_item.fit(data)
    save_object(gs_item, "gs_item")
    save_cv_results(gs_item, "item_cv_results1")
else:
    print("\n✅ Using loaded Item KNN model")

# ------------------- SVD++ (SLOW - Custom Checkpointing!) -------------------
# Check if we already have a trained SVD++ model
algo_svd = load_object("algo_svd")
best_svd_result = load_object("best_svd_result")
svd_results = load_object("svd_full_results")   # FIX: full results list, needed for reporting

if algo_svd is not None and best_svd_result is not None:
    print("\n✅ Using loaded SVD++ model (trained with checkpointing)")
    print(f"   🏆 Best RMSE: {best_svd_result['rmse']:.4f}")
    print(f"   📊 Best params: {best_svd_result['params']}")

    # FIX: algo_svd/best_svd_result can be cached from an OLDER run that
    # predates svd_full_results being saved. If that happens, svd_results
    # will silently be None here and the SVD++ table will never print.
    # Backfill it from the progress checkpoint if possible, so this
    # self-heals instead of failing silently.
    if svd_results is None:
        print("⚠️  svd_full_results not found on disk (stale cache from an older run).")
        progress_file = os.path.join(CHECKPOINT_DIR, "svd_progress" + SUFFIX)
        if os.path.exists(progress_file):
            with open(progress_file, 'rb') as f:
                _checkpoint = pickle.load(f)
            svd_results = _checkpoint.get('results', None)
            if svd_results:
                save_object(svd_results, "svd_full_results")  # backfill for next run
                print(f"✅ Recovered {len(svd_results)} results from svd_progress{SUFFIX} and re-saved as svd_full_results.")
        if svd_results is None:
            print("   No svd_progress checkpoint found either — falling back to best_svd_result only.")
            svd_results = [best_svd_result]  # at least the best row will print
else:
    print("\n" + "="*80)
    print("Tuning SVD++ with PROGRESS CHECKPOINTING...")
    print("="*80)

    # Use custom trainer with checkpointing every 5 models
    algo_svd, best_svd_result, svd_results = train_svd_with_checkpoints(
        data,
        param_grid_svd,
        checkpoint_interval=5
    )

    # Save the trained model and best results
    save_object(algo_svd, "algo_svd")
    save_object(best_svd_result, "best_svd_result")
    # svd_results is already saved inside train_svd_with_checkpoints as "svd_full_results"
    print("\n✅ SVD++ model saved!")

# FIX: make sure the cached best really is the best of all results.
# If not, refit with the correct parameters and drop dependent caches.
true_best = min(svd_results, key=lambda x: x['rmse'])
if true_best['params'] != best_svd_result['params']:
    print("\n⚠️  Cached best SVD++ parameters are wrong.")
    print(f"   Old: {best_svd_result['params']} (RMSE {best_svd_result['rmse']:.4f})")
    print(f"   New: {true_best['params']} (RMSE {true_best['rmse']:.4f})")

    for name in ["oof_pred_svd", "pred_svd", "hybrid_weight_search"]:
        delete_object(name)

    print("\n🚀 Refitting SVD++ on the 80% training set...")
    algo_svd = SVDpp(**true_best['params'])
    algo_svd.fit(data.build_full_trainset())
    best_svd_result = true_best
    save_object(algo_svd, "algo_svd")
    save_object(best_svd_result, "best_svd_result")

# Get best estimators (KNN models are already fit on the FULL 80% training
# set because GridSearchCV was called with refit=True)
algo_user = gs_user.best_estimator['rmse']
algo_item = gs_item.best_estimator['rmse']

# FIX: sanity check that user-based and item-based KNN are actually distinct
# configurations and not accidentally the same fitted object / predictions.
print("\n" + "="*80)
print("SANITY CHECK: User-based vs Item-based KNN")
print("="*80)
print(f"User KNN sim_options: {algo_user.sim_options}")
print(f"Item KNN sim_options: {algo_item.sim_options}")
if algo_user.sim_options.get('user_based') == algo_item.sim_options.get('user_based'):
    print("⚠️  WARNING: both models report the same 'user_based' flag — check your grids!")
else:
    print("✅ Confirmed: models differ on 'user_based' as expected.")

# ===========================================================
#   OUT-OF-FOLD PREDICTIONS ON THE TRAINING SET
#   -> used ONLY to tune hybrid weights (a, b, g)
#   -> the 20% test set is NOT involved in this step
# ===========================================================

print("\n" + "="*80)
print("Generating out-of-fold predictions on the 80% TRAINING set")
print("(for hybrid weight tuning only -- test set untouched)")
print("="*80)

oof_pred_user = load_object("oof_pred_user")
if oof_pred_user is None:
    print("\nGenerating OOF predictions for User-based KNN...")
    oof_pred_user = generate_oof_predictions(KNNBaseline, gs_user.best_params['rmse'], data)
    save_object(oof_pred_user, "oof_pred_user")
else:
    print("\n✅ Using loaded OOF predictions for User-based KNN")

oof_pred_item = load_object("oof_pred_item")
if oof_pred_item is None:
    print("\nGenerating OOF predictions for Item-based KNN...")
    oof_pred_item = generate_oof_predictions(KNNBaseline, gs_item.best_params['rmse'], data)
    save_object(oof_pred_item, "oof_pred_item")
else:
    print("\n✅ Using loaded OOF predictions for Item-based KNN")

oof_pred_svd = load_object("oof_pred_svd")
if oof_pred_svd is None:
    print("\nGenerating OOF predictions for SVD++...")
    oof_pred_svd = generate_oof_predictions(SVDpp, best_svd_result['params'], data)
    save_object(oof_pred_svd, "oof_pred_svd")
else:
    print("\n✅ Using loaded OOF predictions for SVD++")

# ===========================================================
#          TUNE HYBRID WEIGHTS ON OOF PREDICTIONS ONLY
# ===========================================================

oof_user_dict = {(p.uid, p.iid): p.est for p in oof_pred_user}
oof_item_dict = {(p.uid, p.iid): p.est for p in oof_pred_item}
oof_svd_dict = {(p.uid, p.iid): p.est for p in oof_pred_svd}
oof_true_dict = {(p.uid, p.iid): p.r_ui for p in oof_pred_svd}  # r_ui identical across models

oof_common_keys = (set(oof_user_dict.keys()) &
                    set(oof_item_dict.keys()) &
                    set(oof_svd_dict.keys()))

print("\n" + "="*80)
print(f"Tuning hybrid weights on {len(oof_common_keys):,} OOF training predictions...")
print("="*80)

best_weights, best_oof_rmse, hybrid_weight_search_results = search_hybrid_weights(
    oof_user_dict, oof_item_dict, oof_svd_dict, oof_common_keys, oof_true_dict
)
alpha, beta, gamma = best_weights

save_object(hybrid_weight_search_results, "hybrid_weight_search")  # for plotting later

print(f"\n✅ Best Hybrid Weights (from OOF search) → User: {alpha:.2f}, Item: {beta:.2f}, SVD++: {gamma:.2f}")
print(f"✅ Best Hybrid OOF RMSE: {best_oof_rmse:.4f}")
print("ℹ️  These weights were chosen using only the 80% training set (via out-of-fold")
print("   CV predictions), so the 20% holdout test set below is a genuinely unseen")
print("   evaluation of the full pipeline -- hyperparameters, hybrid weights, and all.")

# ===========================================================
#      FINAL MODELS -> PREDICTIONS ON THE HELD-OUT TEST SET
#      (test set touched here for the first and only time)
# ===========================================================

pred_user = load_object("pred_user")
if pred_user is None:
    print("Generating predictions for User-based KNN...")
    pred_user = algo_user.test(testset)
    save_object(pred_user, "pred_user")

pred_item = load_object("pred_item")
if pred_item is None:
    print("Generating predictions for Item-based KNN...")
    pred_item = algo_item.test(testset)
    save_object(pred_item, "pred_item")

pred_svd = load_object("pred_svd")
if pred_svd is None:
    print("Generating predictions for SVD++...")
    pred_svd = algo_svd.test(testset)
    save_object(pred_svd, "pred_svd")

# FIX: sanity check that user/item predictions aren't literally identical
# (which would indicate a bug rather than a genuine tie in performance).
n_identical = sum(
    1 for pu, pi in zip(pred_user, pred_item)
    if pu.uid == pi.uid and pu.iid == pi.iid and abs(pu.est - pi.est) < 1e-9
)
print(f"\n🔍 Identical predictions between User-KNN and Item-KNN: "
      f"{n_identical}/{len(pred_user)} ({100*n_identical/len(pred_user):.1f}%)")
if n_identical == len(pred_user):
    print("⚠️  WARNING: predictions are 100% identical — this strongly suggests a bug "
          "(e.g. algo_item accidentally fit as user-based), not a genuine tie.")

# ===========================================================
#      APPLY THE PRE-TUNED HYBRID WEIGHTS TO THE TEST SET
#      (no weight search happens here -- weights are fixed
#       from the OOF stage above)
# ===========================================================

user_pred_dict = {(p.uid, p.iid): p.est for p in pred_user}
item_pred_dict = {(p.uid, p.iid): p.est for p in pred_item}
svd_pred_dict = {(p.uid, p.iid): p.est for p in pred_svd}

common_keys = set(user_pred_dict.keys()) & set(item_pred_dict.keys()) & set(svd_pred_dict.keys())

hybrid_preds = []
for uid, iid, true_rating in testset:
    if (uid, iid) not in common_keys:
        continue
    est = (alpha * user_pred_dict[(uid, iid)] +
           beta * item_pred_dict[(uid, iid)] +
           gamma * svd_pred_dict[(uid, iid)])
    hybrid_preds.append(Prediction(uid=uid, iid=iid, r_ui=true_rating, est=est, details={}))

# ===========================================================
#                    RANKING METRICS
# ===========================================================

def precision_recall_at_k(predictions, k=10, threshold=3.0):
    user_est_true = defaultdict(list)
    for pred in predictions:
        user_est_true[pred.uid].append((pred.est, pred.r_ui))

    precisions = []
    recalls = []
    user_weights = []

    for uid, user_ratings in user_est_true.items():
        user_ratings.sort(key=lambda x: x[0], reverse=True)
        relevant_count = sum(1 for (_, true_r) in user_ratings if true_r >= threshold)
        if relevant_count == 0:
            continue

        top_k = user_ratings[:min(k, len(user_ratings))]
        relevant_in_topk = sum(1 for (_, true_r) in top_k if true_r >= threshold)

        precision = relevant_in_topk / len(top_k)
        recall = relevant_in_topk / relevant_count

        precisions.append(precision)
        recalls.append(recall)
        user_weights.append(relevant_count)

    if not precisions:
        return 0.0, 0.0, 0.0

    avg_precision = np.average(precisions, weights=user_weights)
    avg_recall = np.average(recalls, weights=user_weights)

    if (avg_precision + avg_recall) > 0:
        f1_score = 2 * (avg_precision * avg_recall) / (avg_precision + avg_recall)
    else:
        f1_score = 0.0

    return avg_precision, avg_recall, f1_score

print("\nCalculating ranking metrics...")
user_precision, user_recall, user_f1 = precision_recall_at_k(pred_user, k=10, threshold=3.0)
item_precision, item_recall, item_f1 = precision_recall_at_k(pred_item, k=10, threshold=3.0)
svd_precision, svd_recall, svd_f1 = precision_recall_at_k(pred_svd, k=10, threshold=3.0)
hybrid_precision, hybrid_recall, hybrid_f1 = precision_recall_at_k(hybrid_preds, k=10, threshold=3.0)

# ===========================================================
#                    FINAL REPORT
# ===========================================================

print("\n" + "="*50)
print("FINAL EVALUATION - COLLABORATIVE FILTERING (20% hold-out)")
print("="*50)
print(f"{'Hybrid CF RMSE':<20}: {accuracy.rmse(hybrid_preds, verbose=False):.4f}")
print(f"{'Hybrid CF MAE':<20}: {mae(hybrid_preds, verbose=False):.4f}")
print(f"Best Weights (tuned via OOF CV on train set): User-KNN={alpha:.2f}, Item-KNN={beta:.2f}, SVD++={gamma:.2f}")

print("\n" + "="*50)
print("BEST HYPERPARAMETERS")
print("="*50)
print("User-based KNN:", gs_user.best_params['rmse'])
print("Item-based KNN:", gs_item.best_params['rmse'])
print("SVD++:", best_svd_result['params'])   # FIX: always available, no gs_svd dependency

print("Hybrid Weights → User-KNN: {:.2f}, Item-KNN: {:.2f}, SVD++: {:.2f}"
      .format(alpha, beta, gamma))

print("\n" + "="*80)
print("HOLDOUT TEST SET PERFORMANCE (20%) - COLLABORATIVE FILTERING")
print("="*80)
print(f"{'MODEL':<20} | {'RMSE':<10} | {'MAE':<10} | {'Precision@10':<12} | {'Recall@10':<12} | {'F1@10':<10}")
print("-"*80)

user_rmse = accuracy.rmse(pred_user, verbose=False)
user_mae = mae(pred_user, verbose=False)
item_rmse = accuracy.rmse(pred_item, verbose=False)
item_mae = mae(pred_item, verbose=False)
svd_rmse = accuracy.rmse(pred_svd, verbose=False)
svd_mae = mae(pred_svd, verbose=False)
hybrid_rmse = accuracy.rmse(hybrid_preds, verbose=False)
hybrid_mae = mae(hybrid_preds, verbose=False)

print(f"{'User-based CF':<20} | {user_rmse:<10.4f} | {user_mae:<10.4f} | {user_precision:<12.4f} | {user_recall:<12.4f} | {user_f1:<10.4f}")
print(f"{'Item-based CF':<20} | {item_rmse:<10.4f} | {item_mae:<10.4f} | {item_precision:<12.4f} | {item_recall:<12.4f} | {item_f1:<10.4f}")
print(f"{'SVD++':<20} | {svd_rmse:<10.4f} | {svd_mae:<10.4f} | {svd_precision:<12.4f} | {svd_recall:<12.4f} | {svd_f1:<10.4f}")
print(f"{'Hybrid CF':<20} | {hybrid_rmse:<10.4f} | {hybrid_mae:<10.4f} | {hybrid_precision:<12.4f} | {hybrid_recall:<12.4f} | {hybrid_f1:<10.4f}")
print("="*80)

# ===========================================================
#                    HYPERPARAMETER RESULTS PRINTING
# ===========================================================

def print_knn_results(cv_results, model_name, gs):
    print("\n" + "="*100)
    print(f"{model_name} - FULL HYPERPARAMETER TUNING RESULTS")
    print("="*100)

    params = cv_results['params']
    mean_rmse = cv_results['mean_test_rmse']
    mean_mae = cv_results['mean_test_mae']
    std_rmse = cv_results['std_test_rmse']

    print(f"{'k':<6} | {'min_k':<6} | {'Similarity':<15} | {'User-Based':<10} | {'Mean RMSE':<10} | {'Mean MAE':<10} | {'Std RMSE':<10}")
    print("-" * 100)

    for i in range(len(params)):
        p = params[i]
        k_val = p['k']
        min_k_val = p['min_k']
        sim_name = p['sim_options']['name']
        user_based = "Yes" if p['sim_options']['user_based'] else "No"

        print(f"{k_val:<6} | {min_k_val:<6} | {sim_name:<15} | {user_based:<10} | "
              f"{mean_rmse[i]:.4f}    | {mean_mae[i]:.4f}    | {std_rmse[i]:.4f}")

    print("\n" + "="*70)
    best = gs.best_params['rmse']
    print(f"✅ BEST CONFIGURATION for {model_name}:")
    print(f"   • k          : {best['k']}")
    print(f"   • min_k      : {best['min_k']}")
    print(f"   • Similarity : {best['sim_options']['name']}")
    print(f"   • User-Based : {best['sim_options']['user_based']}")
    print(f"✅ Best CV RMSE : {gs.best_score['rmse']:.4f}")
    print(f"✅ Best CV MAE  : {gs.best_score['mae']:.4f}")
    print("="*70)

def print_svd_results_custom(svd_results, best_svd_result):
    """
    FIX: this replaces the old print_svd_results(cv_results, gs) function,
    which depended on a 'gs_svd' GridSearchCV object that never exists
    (SVD++ is tuned with the custom checkpointed trainer, not GridSearchCV).
    This version reads directly from the custom trainer's results list,
    whose schema is {'params':..., 'rmse':..., 'mae':..., 'fold_rmse':[...], ...}
    rather than sklearn's cv_results dict.
    """
    print("\n" + "="*100)
    print("SVD++ - FULL HYPERPARAMETER TUNING RESULTS")
    print("="*100)

    if not svd_results:
        print("⚠️  No SVD++ results available to print (svd_results is empty/None).")
        return

    print(f"{'n_factors':<10} | {'n_epochs':<8} | {'lr_all':<8} | {'reg_all':<8} | {'Mean RMSE':<10} | {'Mean MAE':<10}")
    print("-" * 100)

    # Sort by RMSE ascending so the best configs are easy to scan at the top
    for r in sorted(svd_results, key=lambda x: x['rmse']):
        p = r['params']
        print(f"{p['n_factors']:<10} | {p['n_epochs']:<8} | {p['lr_all']:<8} | {p['reg_all']:<8} | "
              f"{r['rmse']:.4f}    | {r['mae']:.4f}")

    print("\n" + "="*70)
    print("✅ BEST CONFIGURATION for SVD++:")
    print(f"   • n_factors : {best_svd_result['params']['n_factors']}")
    print(f"   • n_epochs  : {best_svd_result['params']['n_epochs']}")
    print(f"   • lr_all    : {best_svd_result['params']['lr_all']}")
    print(f"   • reg_all   : {best_svd_result['params']['reg_all']}")
    print(f"✅ Best CV RMSE : {best_svd_result['rmse']:.4f}")
    print(f"✅ Best CV MAE  : {best_svd_result['mae']:.4f}")
    print("="*70)

# Print results
user_cv = load_cv_results("user_cv_results1")
item_cv = load_cv_results("item_cv_results1")

if user_cv: print_knn_results(user_cv, "USER-BASED KNN", gs_user)
if item_cv: print_knn_results(item_cv, "ITEM-BASED KNN", gs_item)

# FIX: this now actually runs, using the custom results + printer instead of
# the old broken "if svd_cv: print_svd_results(svd_cv, gs_svd)" which silently
# never fired because svd_cv was always None and gs_svd was never defined.
print_svd_results_custom(svd_results, best_svd_result)

print("\n" + "="*80)
print("✅ ALL PROCESSES COMPLETED SUCCESSFULLY!")
print("="*80)