import pandas as pd
import numpy as np
from scipy.stats import spearmanr, pearsonr
from libpysal.weights import DistanceBand
from esda.moran import Moran_BV
from sklearn.metrics import pairwise_distances

def compute_scc_pcc(pro_gt, pro_preds):
    """Compute SCC and PCC between ground truth and prediction.

    Parameters
    ----------
    pro_gt : pd.DataFrame
        Ground truth of protein expression.
    
    pro_preds : pd.DataFrame
        Predicted protein expression.

    Returns
    -------
    pd.DataFrame
        Protein-level SCC and PCC.
    """
    columns = pro_gt.columns
    scc_results = []
    pcc_results = []
    for col in columns:
        gt_values = np.array(pro_gt[col], dtype=float)
        pred_values = np.array(pro_preds[col], dtype=float)
        if np.ptp(gt_values) == 0 or np.ptp(pred_values) == 0:
            scc, pcc = 0.0, 0.0
        else:
            scc, _ = spearmanr(gt_values, pred_values)
            pcc, _ = pearsonr(gt_values, pred_values)
        scc_results.append({'Protein': col, 'Spearman Coefficient': np.nan_to_num(scc, nan=0.0)})
        pcc_results.append({'Protein': col, 'Pearman Coefficient': np.nan_to_num(pcc, nan=0.0)})
    
    scc_df = pd.DataFrame(scc_results)
    pcc_df = pd.DataFrame(pcc_results)
    final_df = pd.concat([scc_df, pcc_df], axis=1)
    final_df = final_df.loc[:,~final_df.columns.duplicated()].copy()

    final_df = final_df.sort_values(by='Spearman Coefficient', ascending=False)
    return final_df.reset_index(drop=True)


def suggest_distance_threshold(coordinates, method='knn', k=6):
    if method == 'knn':
        # Use NearestNeighbors instead of a full N x N distance matrix, reducing memory from O(N^2) to O(N*k).
        # When querying the training set itself, column 0 returned by kneighbors is the query point at distance 0.
        # Request k+1 neighbors and use distances[:, k] to obtain the kth nearest other point.
        from sklearn.neighbors import NearestNeighbors
        nn = NearestNeighbors(n_neighbors=k + 1, algorithm='auto')
        nn.fit(coordinates)
        distances, _ = nn.kneighbors(coordinates)
        kth_distances = distances[:, k]  # Skip index 0 (the query point) and select the kth nearest other point.
        threshold = np.percentile(kth_distances, 75)
        
    elif method == 'percentile':
        dist_matrix = pairwise_distances(coordinates)
        upper_tri = dist_matrix[np.triu_indices_from(dist_matrix, k=1)]
        threshold = np.percentile(upper_tri, 10) 
        
    elif method == 'mean_std':
        dist_matrix = pairwise_distances(coordinates)
        upper_tri = dist_matrix[np.triu_indices_from(dist_matrix, k=1)]
        threshold = np.mean(upper_tri) + 0.5 * np.std(upper_tri)
    
    return threshold

def compute_moran(pro_gt, pro_preds, coords, th_method='knn', th_k=6):
    """Compute Moran BV between ground truth and prediction.

    Parameters
    ----------
    pro_gt : pd.DataFrame
        Ground truth of protein expression.
    
    pro_preds : pd.DataFrame
        Predicted protein expression.

    coords : np.array
        Coodinates of the bins/spots.

    th_method : str
        Distance threshold of distance matrix construction.

    th_k : int
        K nearest neighbors.

    Returns
    -------
    pd.DataFrame
        Protein-level Moran BV.
    """
    # spatialciteseq & private: coords = np.array(list(zip(pro_test.obs['array_row'].values, pro_test.obs['array_col'].values)))
    # sptereociteseq: coords = pro_test.obsm['spatial]

    threshold = suggest_distance_threshold(coords, method=th_method, k=th_k)
    w = DistanceBand(coords, threshold=threshold)

    pro_names = list(pro_gt.columns.values)
    moran_bv_results = []
    for pn in pro_names:
        gt_values = np.array(pro_gt[pn], dtype=float)
        pred_values = np.array(pro_preds[pn], dtype=float)
        if np.ptp(gt_values) == 0 or np.ptp(pred_values) == 0:
            moran_bv_value = 0.0
        else:
            moran_bv_value = Moran_BV(gt_values, pred_values, w, permutations=0).I
        moran_bv_results.append({'Protein': pn, 'Moran_BV': np.nan_to_num(moran_bv_value, nan=0.0)})

    final_df = pd.DataFrame(moran_bv_results)

    final_df = final_df.sort_values(by='Moran_BV', ascending=False)
    return final_df.reset_index(drop=True)
