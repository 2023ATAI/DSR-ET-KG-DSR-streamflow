#!/usr/bin/env python
# coding: utf-8


# External packages
import numpy as np
from configs import config
import torch
from sym_r import sr
from utils import read_logs


def SquashedNRMSE (y_target, y_pred,):
    """
    Squashed NRMSE reward.
    Parameters
    ----------
    y_target : torch.tensor of shape (?,) of float
        Target output data_utils.
    y_pred   : torch.tensor of shape (?,) of float
        Predicted data_utils.
    Returns
    -------
    reward : torch.tensor float
        Reward encoding prediction vs target discrepancy in [0,1].
    """
    sigma_targ = y_target.std()
    RMSE = np.sqrt(np.mean((y_pred-y_target)**2))
    NRMSE = (1/sigma_targ)*RMSE
    reward = 1/(1 + NRMSE)
    return reward,RMSE

if __name__ == '__main__':

    # Seed
    seed = 0
    np.random.seed(seed)
    torch.manual_seed(seed)
    feature = 8
    processdata = False
    # if processdata :
    #     fdata = np.load('./dataset/field_data.npy')
    #     ldata = np.load('./dataset/lab_data.npy')
    #     data = np.vstack((fdata, ldata))
    #     # 生成随机索引数组并打乱
    #     random_indices = np.arange(data.shape[0])
    #     np.random.shuffle(random_indices)
    #     # 计算按照8:2比例的划分点
    #     split_index = int(data.shape[0] * 8 / 10)
    #     # 根据打乱后的索引随机抽取数组中的元素
    #     train_data = data[random_indices[:split_index]]  # 抽取8部分
    #     test_data = data[random_indices[split_index:]]  # 抽取2部分
    #
    #     x_train = train_data[:,:5]
    #     y_train = train_data[:,5]
    #     x_test = test_data[:,:5]
    #     y_test = test_data[:,5]
    #     np.save('./dataset/y_train.npy',y_train)
    #     np.save('./dataset/x_train.npy',x_train)
    #     np.save('./dataset/x_test.npy',x_test)
    #     np.save('./dataset/y_test.npy',y_test)
    # else:
    #     x_train = np.load('./dataset/x_train.npy')
    #     y_train = np.load('./dataset/y_train.npy')

    # x_train = np.load('./dataset/dataset_MS/x_train_1.npy')
    # y_train = np.load('./dataset/dataset_MS/y_train_1.npy')
    # x_train = x_train[:,:5]
    # # ______________________________________________________________________________________________________________________________________
    # X = x_train.T
    # Y = y_train
    ####################
    data = np.load("./dataset/207900_39_norm.npy")
    X =  data.transpose()
    #X = np.delete(X,[,-1], axis=0)
    X = X[[0,1, 2,14, 16, 17,18,19], :]

    #print(f"{X[:,:1]} X is here")
    print(X.shape)
    Y = data[:,-1]
    Y = Y * 0.1
    ####################

    # data = np.load("./dataset/end.npy",allow_pickle=True)
    # X= data[:,:3].astype(float)
    # print(X)
    # X =  X.transpose()
    # y = data[:,-1]
    # valid_mask = ~np.isnan(y)  # 反转 `isnan()` 返回的布尔值，标记不是 NaN 的数据
    #
    # # 使用掩码过滤掉 NaN 值
    # Y_clean = y[valid_mask]
    # Y = Y_clean
    ###########################
    # ______________________________________________________________________________________________________________________________________
    
    
    
    
                   
    X_names = [
    'prcp', 'tmean', 'Pet', 
    'area_gages2', 'lai_max', 'lai_diff', 'gvf_max', 'gvf_diff'
]
        
               
               
         #X_units = [[1, 0, -3], [0, 0, 0],[0, 0, 0],[0, 0, 0],[0, 0, 0]]
    #p_seasonality,high_prec_freq,dom_land_cover_frac,dom_land_cover,soil_conductivity,max_water_content,geol_porosity,geol_permeability(8)
    fixed_consts = [1.,]
    #fixed_consts_units = [0, 0, 0],
    #(3)
    free_consts_names = ["a1", "a2","a3","a4"]
    #free_consts_units = [[0, -1, 1],[0, 0,3], [1, 0, 0],[0,0,0]]
    # ______________________________________________________________________________________________________________________________________

    # Running SR task
    expression, logs = sr.SR(X, Y,X_names=X_names,y_name="ET",fixed_consts=fixed_consts,free_consts_names=free_consts_names,run_config=config.config0,)
    # expression, logs = sr.SR(X, Y,X_names=X_names,X_units=X_units,y_name="Ks",y_units=[0, -1, 1],
    #                          fixed_consts=fixed_consts,fixed_consts_units=fixed_consts_units,free_consts_names=free_consts_names,
    #                          free_consts_units=free_consts_units,run_config=config.config0,)



    # Inspecting the best expression found
    # In ascii
    print("\nIn ascii:")
    print(expression.get_infix_pretty(do_simplify=True))
    # In latex
    print("\nIn latex")
    print(expression.get_infix_latex(do_simplify=True))
    # Free constants values
    print("\nFree constants values")
    print(expression.free_const_values.cpu().detach().numpy())

    # ### Inspecting pareto front expressions

    # In[ ]:

    # Inspecting pareto front expressions
    pareto_front_complexities, pareto_front_expressions, pareto_front_r, pareto_front_rmse = logs.get_pareto_front()
    for i, prog in enumerate(pareto_front_expressions):
        # Showing expression
        print(prog.get_infix_pretty(do_simplify=True))
        # Showing free constant
        free_consts = prog.free_const_values.detach().cpu().numpy()
        for j in range(len(free_consts)):
            print("%s = %f" % (prog.library.free_const_names[j], free_consts[j]))
        # Showing RMSE
        print("RMSE = {:e}".format(pareto_front_rmse[i]))
        print("-------------\n")

    # ### Loading pareto front expressions from log file

    # In[ ]:

    # Loading pareto front expressions from .csv log file as sympy expressions
    sympy_expressions = read_logs.read_pareto_csv("./SR_curves_pareto.csv")
    for expr in sympy_expressions:
        print(expr)

    # In[ ]:
