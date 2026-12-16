import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import ConfusionMatrixDisplay
from .utils import generate_confusion_matrix
from .network import NeuralNetwork


output_dir = Path("outputs")
output_dir.mkdir(exist_ok = True)

def visualize2D_bcl(X_test: np.ndarray,
                   Y_test: np.ndarray,
                   model: NeuralNetwork,
                   title: str = 'A Classification Problem', filename:str = None) -> None:
    """
    :param X_test: features, shape: (N,d)
    :param Y_test: shape: (N,1), either 0 or 1
    :param title: title of the classification problem considered.
    :param filename: the name under which the file is saved.
    """   
    fig, ax = plt.subplots()
    # First, we retrieve the classes from the dataset.
    c_0 = X_test[Y_test[:,0] == 0] 
    c_1 = X_test[Y_test[:,0] == 1] 
    
    # Then, we compute the predictions.
    Y_pred = model.forward(X_test)
    
    c_0_pred = X_test[Y_pred[:,0] <= 0.5]
    c_1_pred = X_test[Y_pred[:,0] > 0.5]
    
    classes = [c_0,c_1]
    colors = ['blue', 'red']
    
    for j in range(2):
    # split x and y coordinates x = c_0[:,0], y = c_0[:,1]
        ax.scatter(classes[j][:,0], classes[j][:,1], color = colors[j])
        
    ax.set(xlabel=r'$x_1$', ylabel=r'$x_2$',
            title = title)
    
    # generate points in the square (-1,1)x(-1,1)
    x_1_max = np.max(X_test[:, 0])
    x_1_min = np.min(X_test[:, 0])
    x_2_max = np.max(X_test[:, 1])
    x_2_min = np.min(X_test[:, 1])

    diam_1 = x_1_max - x_1_min
    diam_2 = x_2_max - x_2_min
    eps = 0.2
    x_1 = np.linspace(x_1_min - eps*diam_1, x_1_max + eps*diam_2, 2000)
    x_2 = np.linspace(x_2_min - eps*diam_2, x_2_max + eps*diam_2, 2000)
    X_1, X_2 = np.meshgrid(x_1,x_2)
    Points = np.column_stack((X_1.ravel(), X_2.ravel()))
    Z = model.forward(Points)
    Z = Z.reshape(X_1.shape)
    
    # map regions of classification
    ax.contourf(X_1, X_2 , Z, levels = [0., 0.5, 1.], cmap='coolwarm', alpha=0.7)
    # draw line of separation
    ax.contour(X_1, X_2, Z, levels= [0.5], colors = 'black', linewidths = 2)
    plt.show()
    if filename is not None:
        fig.savefig(output_dir / filename)

def visualize2D_reg(X_test: np.ndarray,
                   Y_test: np.ndarray,
                   model_pretrain: NeuralNetwork, model_posttrain: NeuralNetwork,
                   title: str = 'A Regression Problem', filename: str = None) -> None:
    """
    :param X_test: features, shape: (N,d)
    :param Y_test: shape: (N,1), components real-valued.
    :param title: title of the classification problem considered.
    :param filename: the name under which the file is saved.
    """   
    fig, ax = plt.subplots()
 
    ax.set(xlabel= r'$x$', ylabel=r'$y$', title = title)
    Y_pred_pre = model_pretrain.forward(X_test) 
    Y_pred_post = model_posttrain.forward(X_test)
    ax.scatter(X_test,Y_test, color = 'black', alpha = 0.3)
    ax.plot(X_test, Y_pred_pre, color = 'blue', linestyle = '--')
    ax.plot(X_test, Y_pred_post, color = 'red', linestyle = '-')
    ax.legend(['sample','prediction before training','prediction after training'])
    ax.set_facecolor("#f0f4f8")
    plt.show()
    if filename:
        fig.savefig(output_dir / filename)

def visualize_mcl(classes: np.ndarray,
                  labels_true: np.ndarray,
                  labels_pred: np.ndarray, 
                  title: str = 'A Multiclass Classification Problem', filename: str = None):
    """
    ....
    """
    cm = generate_confusion_matrix(classes, labels_true, labels_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix = cm, display_labels = classes)
    disp.plot()
    disp.ax_.set_title(title)
    plt.show()
    if filename:
        fig.savefig(output_dir / filename)    

def plot_image_grid(X, labels_true, labels_pred, img_size, n_x=4, n_y=6, title = None, filename: str = None):
    
    fig, axs = plt.subplots(n_x, n_y, figsize=(n_x * 2, n_y * 2), squeeze=False)
    if type(title) == str: 
        fig.suptitle(title, fontsize=14)
    for row in range(0, n_x):
        for column in range(0, n_y):
            ax = axs[row,column]
            ax.set_axis_off()
            j = n_y*row + column
            img_arr_flat = X[j]
            img_array = img_arr_flat.reshape(img_size)
            ax.imshow(img_array, cmap = "gray")
            label = labels_true[j]
            pred = labels_pred[j]
            if pred == label:
                ax.set_title(f"{pred}", c = "g")
            else:
                ax.set_title(f"{pred} (true: {label})", c = "r")
                
    fig.subplots_adjust(hspace=0.55, wspace=0.25)
    plt.show()
    if filename:
        fig.savefig(output_dir / filename)