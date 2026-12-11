import pandas as pd
import numpy as np
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics.pairwise import cosine_similarity
from libpysal.weights import DistanceBand
from esda.moran import Moran, Moran_BV
from sklearn.metrics import pairwise_distances

def compute_scc(pro_gt, pro_preds):
    columns = pro_gt.columns
    scc_results = []
    for col in columns:
        scc, p = spearmanr(np.array(pro_gt[col], dtype=float), np.array(pro_preds[col], dtype=float))
        scc_results.append({'Protein': col, 'Spearman Coefficient': scc, 'P-value': p})

    return pd.DataFrame(scc_results)

def compute_cos(pro_gt, pro_preds):
    columns = pro_gt.columns
    cos_results = []
    for col in columns:
        cos = cosine_similarity(np.array(pro_gt[col], dtype=float).reshape(1, -1), np.array(pro_preds[col], dtype=float).reshape(1, -1))
        cos_results.append({'Protein': col, 'Cosine': cos[0][0]})

    return pd.DataFrame(cos_results)

def compute_pcc(pro_gt, pro_preds):
    columns = pro_gt.columns
    pcc_results = []
    for col in columns:
        pcc, pcc_p = pearsonr(np.array(pro_gt[col], dtype=float), np.array(pro_preds[col], dtype=float))
        pcc_results.append({'Protein': col, 'Pearman Coefficient': pcc, 'P-value': pcc_p})
    return pd.DataFrame(pcc_results)

def compute_scc_cos_pcc(pro_gt, pro_preds):
    """Compute correlation between ground truth and prediction.

    Parameters
    ----------
    pro_gt : pd.DataFrame
        Ground truth of protein expression.
    
    pro_preds : pd.DataFrame
        Predicted protein expression.

    Returns
    -------
    pd.DataFrame
        Spearman correlation coefficient, cosine similarity, and Pearson correlation coefficient between ground truth and prediction.
    """
    columns = pro_gt.columns
    scc_results = []
    cos_results = []
    pcc_results = []
    for col in columns:
        scc, p = spearmanr(np.array(pro_gt[col], dtype=float), np.array(pro_preds[col], dtype=float))
        scc_results.append({'Protein': col, 'Spearman Coefficient': scc, 'SCC P-value': p})
        cos = cosine_similarity(np.array(pro_gt[col], dtype=float).reshape(1, -1), np.array(pro_preds[col], dtype=float).reshape(1, -1))
        cos_results.append({'Protein': col, 'Cosine': cos[0][0]})
        pcc, pcc_p = pearsonr(np.array(pro_gt[col], dtype=float), np.array(pro_preds[col], dtype=float))
        pcc_results.append({'Protein': col, 'Pearman Coefficient': pcc, 'PCC P-value': pcc_p})
    
    scc_df = pd.DataFrame(scc_results)
    cos_df = pd.DataFrame(cos_results)
    pcc_df = pd.DataFrame(pcc_results)
    final_df = pd.concat([scc_df, cos_df, pcc_df], axis=1)
    final_df = final_df.loc[:,~final_df.columns.duplicated()].copy()

    scc_median = final_df['Spearman Coefficient'].median()
    cos_median = final_df['Cosine'].median()
    pcc_median = final_df['Pearman Coefficient'].median()

    new_row = {
        'Protein': 'Median',
        'Spearman Coefficient': scc_median,
        'SCC P-value': '',
        'Cosine': cos_median,
        'Pearman Coefficient': pcc_median,
        'PCC P-value': ''
    }
    final_df = final_df.sort_values(by='Spearman Coefficient', ascending=False)
    final_df = pd.concat([final_df, pd.DataFrame([new_row])], ignore_index=True)
    return final_df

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
    """Compute Moran's I and Moran BV between ground truth and prediction.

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
        Moran's I and Moran BV of all proteins.
    """
    # spatialciteseq & private: coords = np.array(list(zip(pro_test.obs['array_row'].values, pro_test.obs['array_col'].values)))
    # sptereociteseq: coords = pro_test.obsm['spatial]

    threshold = suggest_distance_threshold(coords, method=th_method, k=th_k)
    w = DistanceBand(coords, threshold=threshold)

    pro_names = list(pro_gt.columns.values)
    moran_i_results = []
    moran_bv_results = []
    for pn in pro_names:
        moran_i = Moran(np.array(pro_gt[pn], dtype=float).reshape(1, -1), w)
        moran_i_results.append({'Protein': pn, 'Moran_I': moran_i.I, 'Moran_I P-value': moran_i.p_sim})
        
        moran_bv = Moran_BV(np.array(pro_gt[pn], dtype=float).reshape(1, -1), np.array(pro_preds[pn], dtype=float).reshape(1, -1), w)
        moran_bv_results.append({'Protein': pn, 'Moran_BV': moran_bv.I, 'Moran_BV P-value': moran_bv.p_sim})

    moran_i_df = pd.DataFrame(moran_i_results)
    moran_bv_df = pd.DataFrame(moran_bv_results)
    final_df = pd.concat([moran_i_df, moran_bv_df], axis=1)
    final_df = final_df.loc[:,~final_df.columns.duplicated()].copy()

    moran_i_median = final_df['Moran_I'].median()
    moran_bv_median = final_df['Moran_BV'].median()

    new_row = {
        'Protein': 'Median',
        'Moran_I': moran_i_median,
        'Moran_I P-value': '',
        'Moran_BV': moran_bv_median,
        'Moran_BV P-value': ''
    }
    final_df = final_df.sort_values(by='Moran_BV', ascending=False)
    final_df = pd.concat([final_df, pd.DataFrame([new_row])], ignore_index=True)
    return final_df
