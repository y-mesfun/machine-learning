import numpy as np
from sklearn.datasets import fetch_california_housing, make_circles, make_moons, load_digits
#from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

import nn_numpy as nn

from nn_numpy.network import generate_params
from nn_numpy.utils import train_test_split, one_hot_encoding, print_acc
from nn_numpy.visualizers import visualize2D_bcl, visualize2D_reg, visualize_mcl, plot_image_grid


np.random.seed(42)

###################################################################################
#                                                                                 #
#                    EXAMPLE 1: Binary Classification                             #
#                                                                                 #
# The task is to differentiate points in the plane (sampled from two different    #
# circles or moons).                                                              #                                                         
###################################################################################

def classify_binary(task: str) -> None:
    """
    Task can be either 'circles' or 'moons'.
    """
    if task == 'circles':
        # Generate data
        N = 1000
        X, y = make_circles(n_samples=N, factor=0.8, noise=0.05, random_state=42)
        Y = y.reshape(-1, 1) # reshape to (N, 1)
    elif task == 'moons':
        # generate data (300 data point with a little noise)
        X, y = make_moons(n_samples=300, noise=0.2, random_state=42)
        Y = y.reshape(-1, 1)  # reshape to (N, 1)

    X_train, Y_train, X_test, Y_test = train_test_split(X, Y, shuffle = False)
    
    # Initialization of Neural Network
    
    # Input (x_1,x_2) coordinates of a point in the plane (therefore input dimension is 2). We use three hidden layers 
    # of decreasing size. Output is a scalar between 0 and 1, so output dimension is 1.
    layer_dims = [2,30,20,12,1]
    weights, biases = generate_params(layer_dims)
    
    # Instantiate a neural network.
    ClassificationModel = nn.NeuralNetwork(weights, 
                                           biases, 
                                           nn.relu, 
                                           nn.grad_relu, 
                                           nn.bce_loss, 
                                           nn.grad_bce_loss, 
                                           task='binary classification')

    # Performance before Training
    ClassificationModel.evaluate(X_test,Y_test)
    
    # Training
    opt = nn.optimizers.SGDM(0.3)
    ClassificationModel.train(X_train, Y_train, optimizer = opt, epochs = 10000, lr = 0.3)
    
    # Model Validation/ Performance after Training
    ClassificationModel.evaluate(X_test,Y_test)
    
    # Visualization
    visualize2D_bcl(X_test, Y_test, ClassificationModel, title = 'The Moon Classification Problem', filename ='bcl_moons.png')

    
###################################################################################
#                                                                                 #
#                EXAMPLE 2: Multiclass Classification                             #
#                                                                                 #
# The task is to classify images of digits ({0,1,....,9}) correctly.              #
###################################################################################




def classify_digits():
    num_classes = 10
    Digits = load_digits(n_class = num_classes)
    digits, label =load_digits(n_class = num_classes, return_X_y = True)
    target = one_hot_encoding(num_classes, label)

    X_train, Y_train, X_test, Y_test = train_test_split(digits, target, shuffle = True)
    weights, biases = generate_params([64, 30, 32, 10])
    
    # Instantiate a neural network.
    ClassificationModel = nn.NeuralNetwork(weights, 
                                           biases, 
                                           nn.relu, 
                                           nn.grad_relu, 
                                           nn.mce_loss, 
                                           nn.grad_mce_loss, 
                                           task='multiclass classification')

    # Performance before training and visualization
    ClassificationModel.evaluate(X_test,Y_test)

    labels_true = np.argmax(Y_test, axis = 1) 
    classes = np.arange(0,10)
    
    n_x =5
    n_y = 5
    n = n_x*n_y
        
    Y_test_pred_pretrain = ClassificationModel.forward(X_test)
    labels_pred_pretrain =  np.argmax(Y_test_pred_pretrain, axis = 1)
    print_acc(labels_true, labels_pred_pretrain)
    plot_image_grid(X_test[0:n],
                    labels_true[0:n],
                    labels_pred_pretrain[0:n],
                    img_size= (8,8),
                    n_x = n_x, n_y = n_y,
                    title = 'Prediction before training', filename = 'mcl_pretrain.png')
    
    visualize_mcl(classes, labels_true, labels_pred_pretrain, "Confusion matrix before training")
            
    # Training
    opt = nn.optimizers.SGD(0.1)
    ClassificationModel.train(X_train, Y_train, optimizer = opt, epochs = 300, lr = 0.1)
    
    # Model Validation and visuaization
    ClassificationModel.evaluate(X_test,Y_test)
    
    Y_test_pred_posttrain = ClassificationModel.forward(X_test)
    labels_pred_posttrain =  np.argmax(Y_test_pred_posttrain, axis = 1)
    print_acc(labels_true, labels_pred_posttrain)
    plot_image_grid(X_test[0:n], labels_true[0:n],
                    labels_pred_posttrain[0:n],
                    img_size= (8,8),
                    n_x = n_x,
                    n_y = n_y,
                    title = 'Prediction after training', filename = 'mcl_posttrain.png')

    visualize_mcl(classes, labels_true, labels_pred_posttrain, "Confusion matrix after training")

###################################################################################
#                                                                                 #
#                         EXAMPLE 3: Regression                                   #
#                                                                                 #
# The task is to fit the graph of an unkonwn target function.                     #
###################################################################################
    
def fit_curve(target_fn):
    np.random.seed(42)
    
    # generate data
    X = np.linspace(-1,1, 1001)[:, None]
    
    Y = target_fn(X)+np.random.normal(loc = 0, scale = 0.1, size = X.shape)

    X_train, Y_train, X_test, Y_test = train_test_split(X, Y)
    
    # initialize model
    layer_dims = [1,32,16,1]
    weights, biases = generate_params(layer_dims)
    RegressionModel0 = nn.NeuralNetwork(weights, biases, nn.tanh, nn.grad_tanh, nn.mse_loss, nn.grad_mse_loss, 'regression')
    RegressionModel1 = RegressionModel0.copy()
    
    # Loss before training
    #Y_pred_0 = RegressionModel0.forward(X_test)
    #Loss_0 = mse_loss(Y,Pred_0)
    
    # training
    RegressionModel1.train(X_train,Y_train, 3000, lr = 0.1)
    order = np.argsort(X_test, axis = 0)[:,0]
    X_test_sorted = X_test[order, 0][:, None]
    Y_test_sorted = Y_test[order]
    visualize2D_reg(X_test_sorted,Y_test_sorted, RegressionModel0, RegressionModel1, filename = "reg_fit_curve.png")



# # # def run_housing_example() -> None:
# # #     np.random.seed(42)
# # #     data = fetch_california_housing()
# # #     x, y = data.data, data.target.reshape(-1, 1)

# # #     x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# # #     scaler_x = StandardScaler()
# # #     scaler_y = StandardScaler()
# # #     x_train_s = scaler_x.fit_transform(x_train)
# # #     x_test_s = scaler_x.transform(x_test)
# # #     y_train_s = scaler_y.fit_transform(y_train)

# # #     w, b = init_mlp([x_train_s.shape[1], 32, 16, 1], scale_factor=1.0)
# # #     reg = NeuralNetwork(w, b, tanh, grad_tanh, mse_loss, grad_mse_loss, task="regression")

# # #     print("\n--- Regression (California Housing) ---")
# # #     reg.fit(x_train_s, y_train_s, epochs=300, lr=0.01, batch_size=128, log_every=100)

# # #     preds_test = scaler_y.inverse_transform(reg.forward(x_test_s))
# # #     mae = np.mean(np.abs(y_test - preds_test))
# # #     rmse = np.sqrt(np.mean((y_test - preds_test) ** 2))
# # #     print(f"Test MAE:  {mae:.4f}")
# # #     print(f"Test RMSE: {rmse:.4f}")


if __name__ == "__main__":
    #classify_binary('moons')
    
    classify_digits()
    
    # def target_fn(X:np.ndarray)-> np.ndarray:
    #     return np.sin(10*X)+4*np.cos(2*X)
    
    # fit_curve(target_fn)


