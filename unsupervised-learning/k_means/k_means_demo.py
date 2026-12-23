import numpy as np
import matplotlib.pyplot as plt
from skimage import data
from sklearn.datasets import make_blobs
from pathlib import Path
from k_means import loss_fn, k_means


folder = Path("outputs")
folder.mkdir(exist_ok = True)

seed = 42

###################################################################################
#                                                                                 #
#                    EXAMPLE 1: Clustering of 2D data points                      #
#                                                                                 #                    
###################################################################################


def k_means_blobs(true_k: int, cluster_std: float = 1.0, scale: float = 1.0, random_states: list[int] = [42]):
    runs = len(random_states)
    fig, axes = plt.subplots(runs, 3, figsize=(15, 20), squeeze = False)
    for i in range(runs):
        random_state = random_states[i]
        X, y, true_centroids = make_blobs(n_samples=300, 
                                          centers=true_k,  
                                          cluster_std=cluster_std, 
                                          return_centers=True,
                                          random_state=random_state)
        
        X = scale*X
        ks = list(range(2, 2*true_k))
        losses_ks, ind_ks, ctr_ks = [], [], []
        for k in ks:
            lst_of_indices, centroids = k_means(X,k, seed=random_state)
            loss = loss_fn(X, lst_of_indices, centroids)
            losses_ks.append(loss)
            ind_ks.append(lst_of_indices)
            ctr_ks.append(centroids)
    
        m = np.argmin(losses_ks)
        pred_k = m + 2
        
        ax = axes[i,0]
        if i == 0:
            ax.set_title("True Clusters", pad = 14, fontsize = 'large') 
        ax.set_xlabel(r"$x_1$")
        ax.set_ylabel(r"$x_2$")
        for j in range(0,true_k):
            cluster = X[y == j]
            ax.scatter(cluster[:,0], cluster[:,1])
            ax.scatter(true_centroids[:,0], true_centroids[:,1], c='black', marker='x')
        
        indices_pred = ind_ks[m]
        centroids_pred = ctr_ks[m]
        
        ax = axes[i,1]
        for j in range(0,pred_k):
            cluster = X[indices_pred[j]]
            ax.scatter(cluster[:,0], cluster[:,1])
        ax.scatter(centroids_pred[:,0], centroids_pred[:,1], c='black', marker='x')
        if i == 0:
            ax.set_title("Predicted Clusters using K-means", pad = 14, fontsize = 'large')
        ax.set_xlabel(r"$x_1$")
        
        ax = axes[i,2]
        ax.plot(ks, losses_ks)
        ax.axvline(true_k + 0.02, color="gray", linestyle="--", label=f"true k={true_k}")
        ax.axvline(pred_k, color="blue", linestyle="--", label=f"predicted k={pred_k}")
        ax.set_xticks(ks)
        ax.set_xlabel("k")
        ax.set_ylabel("loss")
        ax.legend()
        ax.set_facecolor("#f5f5f5")
        if i == 0:
            ax.set_title("Loss across different values for k", pad=14, fontsize='large')
                
    fig.subplots_adjust(hspace=0.4, top=0.88)
    fig.suptitle("Clustering via K-Means Algorithm", fontsize='xx-large', fontweight='bold', y=0.94)
    fig.savefig(folder / "k_means_blobs.png", dpi=200)
#   plt.show()
    

###################################################################################
#                                                                                 #
#                    EXAMPLE 2: Image Segmentation                                #
#                                                                                 #                    
###################################################################################
    

def flatten_img(img: np.ndarray) -> tuple[np.ndarray, tuple[int, int,int]]:
    """
    :param img: an image as a 3D array of shape (size_x,size_y, channels) with values in {0,...,255}.
    :returns: a flattened array of shape (size_x*size_y, channels) and the shape of img.
    """
    (size_x, size_y, channels) = img.shape
    img_flat =img.reshape(size_x * size_y, channels)
    return img_flat, (size_x, size_y, channels)
    
def segment_image(img: np.ndarray, k: int, seed: int | None = None) -> np.ndarray:
    """
    :param img: an image as a 3D array of shape (size_x,size_y, channels) with values in {0,...,255}.
    :param k: number of colors. 
    :param seed: the random seed used in the K-means algorithm.
    :returns: the image segmentation of img, where only k colors are used. 
    """
    img_flat, shape = flatten_img(img)    
    img_seg = np.zeros(img_flat.shape, dtype = int)

    for indices, centroid in zip(*k_means(img_flat.astype(float), k, seed=seed)):
        color = np.round(centroid).astype(int)
        img_seg[indices] = color
        
    img_seg = img_seg.reshape(shape)
    return img_seg

# Visualization
def plot_img_segmentation(img: np.ndarray, n_x: int = 5, n_y: int = 2, seed: int | None = None) -> None:
    """
    :param img: an image as a 3D array of shape (size_x,size_y, channels) with values in {0,...,255}.
    :params n_x, n_y:  width and height of the plot.
    :param seed: the random seed for reproducibility.
    :returns: a plot of shape (n_y,n_x) showing (n_x*n_y - 1) image segmentations of img in increasing order, and
     finally the original image img.
    """
    fig, axs = plt.subplots(n_y,n_x, figsize=(2*n_x, 2*n_y))
    for row in range(0,n_y):
        for column in range(0,n_x):
            ax = axs[row, column]
            num_colors = 2+ n_x*row + column
            if num_colors < n_x*n_y + 1:
                img_seg = segment_image(img, num_colors, seed=seed)
                ax.imshow(img_seg)
                ax.set_axis_off()
                ax.set_title(f"Colors: {num_colors}", pad=8)
                print(f"{num_colors-1}. image segmented.")
            else: 
                ax = axs[n_y-1, n_x-1] 
                ax.imshow(img)
                ax.set_axis_off()
                ax.set_title("Original")
    fig.subplots_adjust(top=0.83, hspace=0.3)
    fig.suptitle("Image Segmentation via K-Means Algorithm", fontsize='x-large', fontweight='bold', y=0.98)
    fig.savefig(folder / "img_segment_astronaut.png")
    plt.show()


# demonstrations
k_means_blobs(true_k = 4, cluster_std = 1.0, scale = 1.0, random_states = [36,38,40,42,1000])
plot_img_segmentation(data.astronaut(), seed=seed)

