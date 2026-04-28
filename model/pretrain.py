import numpy as np
import torch
import torch.nn as nn
import sys
from tqdm import tqdm

import pandas as pd
import matplotlib.pyplot as plt

sys.path.append("..")
from lib.data_prepare import get_dataloaders_from_index_data, get_dataloaders, get_data_with_index
from lib.utils import *
from model_lora import FastST as FastST_lora

import argparse
import configparser
import time
import copy
import math


#trainset_loader, valset_loader, testset_loader = None, None, None

#x_train, x_val, x_test = None, None, None
#y_train, y_val, y_test = None, None, None
data = None
x_train_index, y_train_index =  None, None
x_val_index, y_val_index =  None, None
x_test_index, y_test_index =  None, None

scaler = None
train_size, val_size, test_size = 0,0,0

def set_grad_by_names(model : nn.Module, param_name, grad=True):
    for name, param in model.named_parameters():
        if param_name in name:
            param.requires_grad = grad
        else:
            param.requires_grad = not grad
    
    #for name, param in model.named_parameters():
    #    print(name, param)



def train(args=None, lst_path=None, seed=42, training_mode="p", data_id=0):
    #global x_train
    #global y_train
    global x_train_index
    global y_train_index

    seed_everything(seed)
    device = torch.device(args.gpu)

    # init model
    model = FastST_lora(
        in_dim=args.in_dim, out_dim=args.out_dim, node_num=args.node_num,
        n_hid=args.n_hid, layers=args.layers, feature_num=args.feature_num,
        dropout=args.dropout, tod=args.tod, training_mode=training_mode
    )
    model.to(device)

    if lst_path is not None:
        model.load_state_dict(torch.load(lst_path))

    # freeze lora param
    set_grad_by_names(model, "lora", False)
    
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),lr=args.learning_rate,weight_decay=args.weight_decay)
    
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=args.milestones,
        gamma=args.lr_decay,
        verbose=True,
    )

    #num_train = x_train.shape[0]
    #num_val = x_val.shape[0]
    num_train = train_size - args.in_dim - args.out_dim + 1
    num_val = val_size - args.in_dim - args.out_dim + 1

    num_batch_train = math.ceil(num_train / args.batch_size)
    num_batch_val = math.ceil(num_val / args.batch_size)

    early_stop = 0
    min_mval_mae = 1000.0
    history_mae = []
    tmp_state_dict = model.state_dict()

    t1 = time.time()
    print_log("Start training on {:.4f}".format(t1), log=args.log)

    # start training
    for i in range(1, args.max_epoch+1):
  
        print_log("", log=args.log)
        print_log("Epoch {:03d} training start.".format(i), log=args.log)

        t_tmp = time.time()

        # train phase
        model.train()
        train_mae = [] 

        permutation = np.random.permutation(num_train)
        #x_train = x_train[permutation]
        #y_train = y_train[permutation]
        x_train_index = x_train_index[permutation]
        y_train_index = y_train_index[permutation]
        

        for batch_idx in (range(num_batch_train)):
            start_idx = batch_idx * args.batch_size
            end_idx = min(num_train, (batch_idx + 1) * args.batch_size)
            #x = x_train[start_idx : end_idx]
            #y = y_train[start_idx : end_idx]
            x = data[x_train_index[start_idx : end_idx]]
            y = data[y_train_index[start_idx : end_idx]][..., :1]
            x = torch.from_numpy(x).float().to(device)
            y = torch.from_numpy(y).float().to(device)
            
            optimizer.zero_grad()
            output = model(x, data_id)
            y_pred = scaler.inverse_transform(output)
            y = scaler.inverse_transform(y)

            mae = masked_mae_loss(y_pred,y,0.0)
            mae.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)      
            optimizer.step()

            train_mae.append(mae.item())

        scheduler.step()

        mtrain_mae = np.mean(train_mae)
        print_log("mean train mae : {:.4f}, train time : {:.4f}".format(mtrain_mae, time.time()-t_tmp), log=args.log)

        # val phase
        t_tmp_2 = time.time()
        model.eval()

        val_mae = [] 
        with torch.no_grad():
            for batch_idx in (range(num_batch_val)):
                start_idx = batch_idx * args.batch_size
                end_idx = min(num_val, (batch_idx + 1) * args.batch_size)
                #x = x_val[start_idx : end_idx]
                #y = y_val[start_idx : end_idx]
                x = data[x_val_index[start_idx : end_idx]]
                y = data[y_val_index[start_idx : end_idx]][..., :1]
                x = torch.from_numpy(x).float().to(device)
                y = torch.from_numpy(y).float().to(device)

                output = model(x, data_id)
                y_pred = scaler.inverse_transform(output)
                y = scaler.inverse_transform(y)

                mae = masked_mae_loss(y_pred,y,0.0)
                val_mae.append(mae.item())
        print_log("max GPU Mem : {:.4f} MiB".format(torch.cuda.max_memory_allocated(device) / 1024 / 1024), log=args.log)

        mval_mae = np.mean(val_mae)
        print_log("mean valid mae : {:.4f}, valid time : {:.4f}".format(mval_mae, time.time()-t_tmp_2), log=args.log)

        history_mae.append(mval_mae) 
        tmp_path = args.save+"_seed_"+str(seed)+"_"+str(round(mval_mae, 2))+".pth"

        print_log("Epoch {:03d} training end, time : {:.4f}".format(i, time.time()-t_tmp), log=args.log)

        # early stop & save .pth
        if mval_mae < min_mval_mae:
            print_log("(current best)", log=args.log)
            early_stop = 0
            min_mval_mae = mval_mae
            tmp_state_dict = copy.deepcopy(model.state_dict())
            if data_id == 4:
                torch.save(tmp_state_dict, tmp_path)
        else:
            early_stop += 1
            if early_stop >= args.max_early_stop:
                print_log("Early Stop at epoch {:03d}.".format(i), log=args.log)
                break

    best_idx = np.argmin(history_mae)
    tmp_path = args.save+"_seed_"+str(seed)+"_"+str(round(history_mae[best_idx], 2))+".pth"
    print_log("Best loss on epoch "+str(best_idx+1)+", with path ["+tmp_path+"]", log=args.log)
    torch.save(tmp_state_dict, tmp_path)

    df = pd.DataFrame({"mae":history_mae})
    df.to_csv(args.save_img + str(data_id) + "_loss.csv")

    df.plot(kind="line", linewidth=0.5)
    plt.savefig(args.save_img + str(data_id) + '_loss.png')
    plt.show()

    t2 = time.time()
    print_log("End training on {:.4f}, total time : {:.4f}".format(t2, t2-t1), log=args.log)
    print_log(log=args.log)
    print_log(log=args.log)

    return tmp_path



def print_config(config, log=None):
    print_log("====================config file====================", log=log)
    for text in config.sections():
        print_log("["+text+"]", log=log)
        for key in config[text]:
            print_log(key+"  :  "+str(config[text][key]), log=log)
    print_log("====================config end=====================", log=log)
    print_log(log=log)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-g","--gpu", type=str, default="cpu")
    parser.add_argument("-s", "--random_seed", type=int, default=595)
    args = parser.parse_args()

    config = configparser.ConfigParser()
    config.read("../config/pretrain.conf")


    print_config(config, config["file"]["log"])

    parser.add_argument("--data_path", type=str, default=config["file"]["data_path"])
    parser.add_argument("--save", type=str, default=config["file"]["save_path"])
    parser.add_argument("--save_img", type=str, default=config["file"]["save_img_path"])
    parser.add_argument("--log", type=str, default=config["file"]["log"])

    parser.add_argument("--batch_size", type=int, default=config["data"]["batch_size"])
    parser.add_argument("--in_dim", type=int, default=config["data"]["input_len"])
    parser.add_argument("--out_dim", type=int, default=config["data"]["output_len"])
    parser.add_argument("--train_ratio", type=float, default=config["data"]["train_ratio"])
    parser.add_argument("--val_ratio", type=float, default=config["data"]["val_ratio"])
    parser.add_argument("--tod", type=int, default=config["data"]["time_of_day"])
    parser.add_argument("--feature_num", type=int, default=config["data"]["feature_num"])

    parser.add_argument("--node_num", type=int, default=config["param"]["node_num"])
    parser.add_argument("--n_hid", type=int, default=config["param"]["n_hid"])
    parser.add_argument("--layers", type=int, default=config["param"]["layers"])
    parser.add_argument("--dropout", type=float, default=config["param"]["dropout"])

    parser.add_argument("--learning_rate", type=float, default=config["train"]["learning_rate"])
    parser.add_argument("--weight_decay", type=float, default=config["train"]["weight_decay"])
    milestones = config["train"]["milestones"].split(",")
    parser.add_argument("--milestones", type=list, default=[int(i) for i in milestones])
    parser.add_argument("--lr_decay", type=float, default=config["train"]["lr_decay"])
    parser.add_argument("--max_epoch", type=int, default=config["train"]["max_epoch"])
    parser.add_argument("--max_early_stop", type=int, default=config["train"]["max_early_stop"])

    args = parser.parse_args()

    datasets_list = ["CAD4", "CAD7", "CAD8", "CAD11", "CAD12"]
    training_mode = "p"
    lst_path = None

    for i, dataset in enumerate(datasets_list):
        print_log(f"Start loading dataset : {dataset}.", log=args.log)

        dataset_file = dataset + ".npz"

        # load data
        (
            data, x_train_index, y_train_index, 
            x_val_index, y_val_index,
            x_test_index, y_test_index, 
            scaler,train_size, val_size, test_size
        ) = get_data_with_index(
            args.data_path, dataset_file,
            todnum=args.tod, in_dim=args.in_dim, out_dim=args.out_dim,
            batch_size=args.batch_size, train_ratio=args.train_ratio, val_ratio=args.val_ratio,
            feature_num=args.feature_num,
            log=args.log, need_test=False
        )

        print_log("Load dataset success.", log=args.log)
         
        lst_path = train(args, lst_path, args.random_seed, training_mode=training_mode, data_id=i)


