import torch
import numpy as np
import os
from .utils import print_log, StandardScaler, vrange

# ! X shape: (B, T, N, C)


def get_dataloaders_from_index_data(
    data_dir, data_name, tod=False, dow=False, dom=False, batch_size=64, log=None
):
    data = np.load(os.path.join(data_dir, data_name))["data"].astype(np.float32)

    features = [0]
    if tod:
        features.append(1)
    if dow:
        features.append(2)
    if dom:
        features.append(3)
    data = data[..., features]

    if dow:
        data[...,2] /= 7
    if dom:
        data[...,3] /= 30

    index = np.load(os.path.join(data_dir, "index.npz"))

    train_index = index["train"]  # (num_samples, 3)
    val_index = index["val"]
    test_index = index["test"]

    x_train_index = vrange(train_index[:, 0], train_index[:, 1])
    y_train_index = vrange(train_index[:, 1], train_index[:, 2])
    x_val_index = vrange(val_index[:, 0], val_index[:, 1])
    y_val_index = vrange(val_index[:, 1], val_index[:, 2])
    x_test_index = vrange(test_index[:, 0], test_index[:, 1])
    y_test_index = vrange(test_index[:, 1], test_index[:, 2])

    x_train = data[x_train_index]
    y_train = data[y_train_index][..., :1]
    x_val = data[x_val_index]
    y_val = data[y_val_index][..., :1]
    x_test = data[x_test_index]
    y_test = data[y_test_index][..., :1]

    scaler = StandardScaler(mean=x_train[..., 0].mean(), std=x_train[..., 0].std())

    x_train[..., 0] = scaler.transform(x_train[..., 0])
    x_val[..., 0] = scaler.transform(x_val[..., 0])
    x_test[..., 0] = scaler.transform(x_test[..., 0])

    print_log(f"Trainset:\tx-{x_train.shape}\ty-{y_train.shape}", log=log)
    print_log(f"Valset:  \tx-{x_val.shape}  \ty-{y_val.shape}", log=log)
    print_log(f"Testset:\tx-{x_test.shape}\ty-{y_test.shape}", log=log)

    trainset = torch.utils.data.TensorDataset(
        torch.FloatTensor(x_train), torch.FloatTensor(y_train)
    )
    valset = torch.utils.data.TensorDataset(
        torch.FloatTensor(x_val), torch.FloatTensor(y_val)
    )
    testset = torch.utils.data.TensorDataset(
        torch.FloatTensor(x_test), torch.FloatTensor(y_test)
    )

    trainset_loader = torch.utils.data.DataLoader(
        trainset, batch_size=batch_size, shuffle=True
    )
    valset_loader = torch.utils.data.DataLoader(
        valset, batch_size=batch_size, shuffle=False
    )
    testset_loader = torch.utils.data.DataLoader(
        testset, batch_size=batch_size, shuffle=False
    )

    return trainset_loader, valset_loader, testset_loader, scaler


def get_dataloaders(
        data_dir, data_name, todnum, in_dim=12, out_dim=12, batch_size=16, train_ratio=0.6, val_ratio=0.2, feature_num=3, log=None
    ):
    data = np.load(os.path.join(data_dir, data_name))["data"].astype(np.float32)
    
    # calc size 
    n = data.shape[0]
    train_size = int(n * train_ratio)
    val_size = int(n * val_ratio)
    test_size = n - train_size - val_size

    # add tod & dow & dom
    empty_data = np.empty((data.shape[0], data.shape[1],data.shape[2]+feature_num))
    empty_data[...,:1] = data

    if feature_num >= 1:
        tod = np.array([i % todnum / todnum for i in range(n)])
        empty_data[...,1] = np.repeat(np.expand_dims(tod, 1), data.shape[1], 1)
    if feature_num >= 2:
        dow = np.array([i // todnum % 7 / 7 for i in range(n)])
        empty_data[...,2] = np.repeat(np.expand_dims(dow, 1), data.shape[1], 1)
    if feature_num >= 3:
        dom = np.array([i // todnum % 30 / 30 for i in range(n)])
        empty_data[...,3] = np.repeat(np.expand_dims(dom, 1), data.shape[1], 1)

    data = empty_data

    # split
    train_first_idx = 0
    val_first_idx = train_first_idx + train_size
    test_first_idx = val_first_idx + val_size

    train_st_idx = [i + train_first_idx for i in range(train_size-in_dim-out_dim+1)]
    train_mid_idx = [i + train_first_idx + in_dim for i in range(train_size-in_dim-out_dim+1)]
    train_ed_idx = [i + train_first_idx + in_dim + out_dim for i in range(train_size-in_dim-out_dim+1)]

    val_st_idx = [i + val_first_idx for i in range(val_size-in_dim-out_dim+1)]
    val_mid_idx = [i + val_first_idx + in_dim for i in range(val_size-in_dim-out_dim+1)]
    val_ed_idx = [i + val_first_idx + in_dim + out_dim for i in range(val_size-in_dim-out_dim+1)]

    test_st_idx = [i + test_first_idx for i in range(test_size-in_dim-out_dim+1)]
    test_mid_idx = [i + test_first_idx + in_dim for i in range(test_size-in_dim-out_dim+1)]
    test_ed_idx = [i + test_first_idx + in_dim + out_dim for i in range(test_size-in_dim-out_dim+1)]


    x_train_index = vrange(train_st_idx, train_mid_idx)
    y_train_index = vrange(train_mid_idx, train_ed_idx)
    x_val_index = vrange(val_st_idx, val_mid_idx)
    y_val_index = vrange(val_mid_idx, val_ed_idx)
    x_test_index = vrange(test_st_idx, test_mid_idx)
    y_test_index = vrange(test_mid_idx, test_ed_idx)

    x_train = data[x_train_index]
    y_train = data[y_train_index][..., :1]
    x_val = data[x_val_index]
    y_val = data[y_val_index][..., :1]
    x_test = data[x_test_index]
    y_test = data[y_test_index][..., :1]

    scaler = StandardScaler(mean=x_train[..., 0].mean(), std=x_train[..., 0].std())

    x_train[..., 0] = scaler.transform(x_train[..., 0])
    x_val[..., 0] = scaler.transform(x_val[..., 0])
    x_test[..., 0] = scaler.transform(x_test[..., 0])

    print_log(f"Trainset:\tx-{x_train.shape}\ty-{y_train.shape}", log=log)
    print_log(f"Valset:  \tx-{x_val.shape}  \ty-{y_val.shape}", log=log)
    print_log(f"Testset:\tx-{x_test.shape}\ty-{y_test.shape}", log=log)

    trainset = torch.utils.data.TensorDataset(
        torch.FloatTensor(x_train), torch.FloatTensor(y_train)
    )
    valset = torch.utils.data.TensorDataset(
        torch.FloatTensor(x_val), torch.FloatTensor(y_val)
    )
    testset = torch.utils.data.TensorDataset(
        torch.FloatTensor(x_test), torch.FloatTensor(y_test)
    )

    trainset_loader = torch.utils.data.DataLoader(
        trainset, batch_size=batch_size, shuffle=True
    )
    valset_loader = torch.utils.data.DataLoader(
        valset, batch_size=batch_size, shuffle=False
    )
    testset_loader = torch.utils.data.DataLoader(
        testset, batch_size=batch_size, shuffle=False
    )

    return trainset_loader, valset_loader, testset_loader, scaler

    
def get_data_with_index(
        data_dir, data_name, todnum, in_dim=12, out_dim=12, batch_size=16, train_ratio=0.6, val_ratio=0.2, feature_num=3, log=None, few_shot=False, need_test=True
    ):
    data = np.load(os.path.join(data_dir, data_name))["data"].astype(np.float32)
    
    if data.ndim == 2:
        data = data[:, :, np.newaxis]
    
    print_log(f"Data:\tx-{data.shape}", log=log)

    # calc size 
    n = data.shape[0]
    train_size = int(n * train_ratio)
    val_size = int(n * val_ratio)
    test_size = n - train_size - val_size

    # add tod & dow & dom
    empty_data = np.empty((data.shape[0], data.shape[1],data.shape[2]+feature_num))
    empty_data[...,:1] = data

    if feature_num >= 1:
        tod = np.array([i % todnum / todnum for i in range(n)])
        empty_data[...,1] = np.repeat(np.expand_dims(tod, 1), data.shape[1], 1)
    if feature_num >= 2:
        dow = np.array([i // todnum % 7 / 7 for i in range(n)])
        empty_data[...,2] = np.repeat(np.expand_dims(dow, 1), data.shape[1], 1)
    if feature_num >= 3:
        dom = np.array([i // todnum % 30 / 30 for i in range(n)])
        empty_data[...,3] = np.repeat(np.expand_dims(dom, 1), data.shape[1], 1)

    data = empty_data

    # split
    train_first_idx = 0
    val_first_idx = train_first_idx + train_size
    test_first_idx = val_first_idx + val_size

    # few shot
    if few_shot is True:
        train_size = int(train_size * 0.1)


    train_st_idx = [i + train_first_idx for i in range(train_size-in_dim-out_dim+1)]
    train_mid_idx = [i + train_first_idx + in_dim for i in range(train_size-in_dim-out_dim+1)]
    train_ed_idx = [i + train_first_idx + in_dim + out_dim for i in range(train_size-in_dim-out_dim+1)]

    val_st_idx = [i + val_first_idx for i in range(val_size-in_dim-out_dim+1)]
    val_mid_idx = [i + val_first_idx + in_dim for i in range(val_size-in_dim-out_dim+1)]
    val_ed_idx = [i + val_first_idx + in_dim + out_dim for i in range(val_size-in_dim-out_dim+1)]

    if need_test:
        test_st_idx = [i + test_first_idx for i in range(test_size-in_dim-out_dim+1)]
        test_mid_idx = [i + test_first_idx + in_dim for i in range(test_size-in_dim-out_dim+1)]
        test_ed_idx = [i + test_first_idx + in_dim + out_dim for i in range(test_size-in_dim-out_dim+1)]


    x_train_index = vrange(train_st_idx, train_mid_idx)
    y_train_index = vrange(train_mid_idx, train_ed_idx)
    x_val_index = vrange(val_st_idx, val_mid_idx)
    y_val_index = vrange(val_mid_idx, val_ed_idx)
    if need_test:
        x_test_index = vrange(test_st_idx, test_mid_idx)
        y_test_index = vrange(test_mid_idx, test_ed_idx)
    else:
        x_test_index = []
        y_test_index = []

    #x_train = data[x_train_index]
    #y_train = data[y_train_index][..., :1]
    #x_val = data[x_val_index]
    #y_val = data[y_val_index][..., :1]
    #x_test = data[x_test_index]
    #y_test = data[y_test_index][..., :1]
    data_train = data[train_first_idx : train_first_idx + train_size]
    #data_val = data[val_first_idx : test_first_idx]
    #data_test = data[test_first_idx : ]


    #scaler = StandardScaler(mean=x_train[..., 0].mean(), std=x_train[..., 0].std())
    scaler = StandardScaler(mean=data_train[..., 0].mean(), std=data_train[..., 0].std())


    #x_train[..., 0] = scaler.transform(x_train[..., 0])
    #x_val[..., 0] = scaler.transform(x_val[..., 0])
    #x_test[..., 0] = scaler.transform(x_test[..., 0])
    #data_train[..., 0] = scaler.transform(data_train[..., 0])
    #data_val[..., 0] = scaler.transform(data_val[..., 0])
    #data_test[..., 0] = scaler.transform(data_test[..., 0])
    data[..., 0] = scaler.transform(data[..., 0])


    #print_log(f"Trainset:\tx-{x_train.shape}\ty-{y_train.shape}", log=log)
    #print_log(f"Valset:  \tx-{x_val.shape}  \ty-{y_val.shape}", log=log)
    #print_log(f"Testset:\tx-{x_test.shape}\ty-{y_test.shape}", log=log)
    #print_log(f"Data:\tx-{data.shape}", log=log)
    #print_log(f"X_Train_Index:\t{x_train_index}", log=log)
    #print_log(f"Y_Train_Index:\t{y_train_index}", log=log)

    
    return data, x_train_index, y_train_index,  \
        x_val_index, y_val_index,   \
        x_test_index, y_test_index,   \
        scaler, train_size, val_size, test_size
