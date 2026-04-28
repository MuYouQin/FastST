import sys
sys.path.append("..")
from lib.data_prepare import get_dataloaders_from_index_data, get_data_with_index

(
    #x_train,y_train,
    #x_val,y_val,
    #x_test,y_test,
    data, x_train_index, y_train_index, 
            x_val_index, y_val_index,
            x_test_index, y_test_index, 
            scaler,train_size, val_size, test_size
) = get_data_with_index(
    "../data/SD", "flowsd.npz",
    todnum=96, in_dim=12, out_dim=12,
    batch_size=64, train_ratio=0.6, val_ratio=0.2,
    feature_num=2,
)


print(data[:, :, 0].mean(), data[:, :, 0].std())

