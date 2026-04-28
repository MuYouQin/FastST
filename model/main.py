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
from my_model import FastST
from model_lora import FastST as FastST_lora

from util_model import gwnet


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



def train(args=None, seed=42, model_path=None, training_mode="p"):
    #global x_train
    #global y_train
    global x_train_index
    global y_train_index

    seed_everything(seed)
    device = torch.device(args.gpu)

    # init model
    if training_mode == "p":
        model = FastST(
            in_dim=args.in_dim, out_dim=args.out_dim, node_num=args.node_num,
            n_hid=args.n_hid, layers=args.layers, feature_num=args.feature_num,
            dropout=args.dropout, tod=args.tod
        )
        #model = gwnet(device=device, num_nodes=args.node_num, dropout=args.dropout, in_dim=args.feature_num+1, out_dim=args.out_dim)
    else:
        model = FastST_lora(
            in_dim=args.in_dim, out_dim=args.out_dim, node_num=args.node_num,
            n_hid=args.n_hid, layers=args.layers, feature_num=args.feature_num,
            dropout=args.dropout, tod=args.tod, training_mode=training_mode
        )
    model.to(device)
    #model.cuda()
    #nn.DataParallel(model, [0,1])

    # freeze lora param
    if training_mode == "p":
        set_grad_by_names(model, "lora", False)
    else:
        model.load_state_dict(torch.load(model_path))
        set_grad_by_names(model, "lora", True)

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
    print_log("Start training on {:.4f}, seed : {:03d}".format(t1, seed), log=args.log)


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
        

        for batch_idx in tqdm(range(num_batch_train)):
            start_idx = batch_idx * args.batch_size
            end_idx = min(num_train, (batch_idx + 1) * args.batch_size)
            #x = x_train[start_idx : end_idx]
            #y = y_train[start_idx : end_idx]
            x = data[x_train_index[start_idx : end_idx]]
            y = data[y_train_index[start_idx : end_idx]][..., :1]
            x = torch.from_numpy(x).float().to(device)
            y = torch.from_numpy(y).float().to(device)
            
            optimizer.zero_grad()
            output = model(x)
            y_pred = scaler.inverse_transform(output)
            y = scaler.inverse_transform(y)

            mae = masked_mae_loss(y_pred,y,0.0)
            mae.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)      
            optimizer.step()

            train_mae.append(mae.item())

        scheduler.step()

        print_log("max GPU Mem(after train) : {:.4f} MiB".format(torch.cuda.max_memory_allocated(device) / 1024 / 1024), log=args.log)
        mtrain_mae = np.mean(train_mae)
        print_log("mean train mae : {:.4f}, train time : {:.4f}".format(mtrain_mae, time.time()-t_tmp), log=args.log)


        # val phase
        t_tmp_2 = time.time()
        model.eval()

        val_mae = [] 
        with torch.no_grad():
            for batch_idx in tqdm(range(num_batch_val)):
                start_idx = batch_idx * args.batch_size
                end_idx = min(num_val, (batch_idx + 1) * args.batch_size)
                #x = x_val[start_idx : end_idx]
                #y = y_val[start_idx : end_idx]
                x = data[x_val_index[start_idx : end_idx]]
                y = data[y_val_index[start_idx : end_idx]][..., :1]
                x = torch.from_numpy(x).float().to(device)
                y = torch.from_numpy(y).float().to(device)

                output = model(x)
                y_pred = scaler.inverse_transform(output)
                y = scaler.inverse_transform(y)

                mae = masked_mae_loss(y_pred,y,0.0)
                val_mae.append(mae.item())

        print_log("max GPU Mem(after valid) : {:.4f} MiB".format(torch.cuda.max_memory_allocated(device) / 1024 / 1024), log=args.log)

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
            if i > 40:
                torch.save(tmp_state_dict, tmp_path)
            if i > 20:
                _ = test(args=args, train_model=model, to_log=True, save_img=False, training_mode=training_mode)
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
    df.to_csv(args.save_img + "_loss.csv")

    df.plot(kind="line", linewidth=0.5)
    plt.savefig(args.save_img + '_loss.png')
    plt.show()

    t2 = time.time()
    print_log("End training on {:.4f}, total time : {:.4f}, seed : {:03d}".format(t2, t2-t1, args.random_seed), log=args.log)
    print_log(log=args.log)
    print_log(log=args.log)

    # test
    test_mae = test(args=args, model_path=tmp_path, to_log=True, training_mode=training_mode)

    return tmp_path, test_mae


@torch.no_grad()
def test(args=None, train_model=None, model_path=None, to_log=False, save_img=True, training_mode="p"):
    device = torch.device(str(args.gpu))

    if train_model is not None:
        model = train_model
        model.eval()
    elif model_path is not None:
        if training_mode == "p":
            model = FastST(
                in_dim=args.in_dim, out_dim=args.out_dim, node_num=args.node_num,
                n_hid=args.n_hid, layers=args.layers, feature_num=args.feature_num,
                dropout=args.dropout, tod=args.tod
            )
        else:
            model = FastST_lora(
                in_dim=args.in_dim, out_dim=args.out_dim, node_num=args.node_num, 
                n_hid=args.n_hid, layers=args.layers, feature_num=args.feature_num,
                dropout=args.dropout, tod=args.tod, training_mode=training_mode
            )
        model.to(device)
        #model.cuda()
        #nn.DataParallel(model, [0,1])

        model.load_state_dict(torch.load(model_path))
        model.eval()

    # test
    y_pred = []
    y_real = []

    #num_test = x_test.shape[0]
    num_test = test_size - args.in_dim - args.out_dim + 1
    num_batch_test = math.ceil(num_test / args.batch_size)

    with torch.no_grad():
        for batch_idx in tqdm(range(num_batch_test)):
            start_idx = batch_idx * args.batch_size
            end_idx = min(num_test, (batch_idx + 1) * args.batch_size)
            #x = x_test[start_idx : end_idx]
            #y = y_test[start_idx : end_idx]
            x = data[x_test_index[start_idx : end_idx]]
            y = data[y_test_index[start_idx : end_idx]][..., :1]
            x = torch.from_numpy(x).float().to(device)
            y = torch.from_numpy(y).float().to(device)

            y_tmp = model(x)
            y_tmp = scaler.inverse_transform(y_tmp)
            y = scaler.inverse_transform(y)

            y_pred.append(y_tmp)
            y_real.append(y)

    y_pred = torch.cat(y_pred, dim=0)
    y_real = torch.cat(y_real, dim=0)
        
    mae_avg, rmse_avg, mape_avg = metric(y_pred, y_real) 
    mae_12, rmse_12, mape_12 = metric(y_pred[:,11,:,:], y_real[:,11,:,:])
    mae_6, rmse_6, mape_6 = metric(y_pred[:,5,:,:], y_real[:,5,:,:])
    mae_3, rmse_3, mape_3 = metric(y_pred[:,2,:,:], y_real[:,2,:,:])

    if to_log:
        print_log("MAE, RMSE, MAPE : \n3 : {:.4f},{:.4f},{:.4f} \n6 : {:.4f},{:.4f},{:.4f} \n12 : {:.4f},{:.4f},{:.4f} \navg : {:.4f},{:.4f},{:.4f}".format(
            mae_3, rmse_3, mape_3, 
            mae_6, rmse_6, mape_6, 
            mae_12, rmse_12, mape_12, 
            mae_avg, rmse_avg, mape_avg
        ), log=args.log)
    else:
        print("MAE, RMSE, MAPE : \n3 : {:.4f},{:.4f},{:.4f} \n6 : {:.4f},{:.4f},{:.4f} \n12 : {:.4f},{:.4f},{:.4f} \navg : {:.4f},{:.4f},{:.4f}".format(
            mae_3, rmse_3, mape_3, 
            mae_6, rmse_6, mape_6, 
            mae_12, rmse_12, mape_12, 
            mae_avg, rmse_avg, mape_avg
        ))

    if save_img is False:
        return mae_avg
    
    y12 = y_real[:500,11,99,0].cpu().detach().numpy()
    yhat12 = y_pred[:500,11,99,0].cpu().detach().numpy()
    y6 = y_real[:500,5,99,0].cpu().detach().numpy()
    yhat6 = y_pred[:500,5,99,0].cpu().detach().numpy()
    y3 = y_real[:500,2,99,0].cpu().detach().numpy()
    yhat3 = y_pred[:500,2,99,0].cpu().detach().numpy()


    df12 = pd.DataFrame({'real12':y12,'pred12':yhat12})
    df6 = pd.DataFrame({'real6':y6,'pred6':yhat6})
    df3 = pd.DataFrame({'real3':y3,'pred3':yhat3})

    df12.to_csv(args.save_img +'_12.csv',index=False)
    df6.to_csv(args.save_img +'_6.csv',index=False)
    df3.to_csv(args.save_img +'_3.csv',index=False)

    df12.plot(kind="line", linewidth=0.5)
    plt.savefig(args.save_img + '_12.png')

    df6.plot(kind="line", linewidth=0.5)
    plt.savefig(args.save_img + '_6.png')

    df3.plot(kind="line", linewidth=0.5)
    plt.savefig(args.save_img + '_3.png')

    plt.show()

    return mae_avg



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
    parser.add_argument("-d", "--dataset", type=str, default="PEMS08")
    parser.add_argument("-g","--gpu", type=str, default="cpu")
    parser.add_argument("--test_only", action="store_true")
    parser.add_argument("-p", "--model_path", type=str, default="")
    parser.add_argument("-s", "--random_seed", type=int, default=595)
    parser.add_argument("--fine_tuning", action="store_true")
    args = parser.parse_args()

    config = configparser.ConfigParser()
    if args.fine_tuning:
        config.read("../config/"+args.dataset+"_lora.conf")
    else:
        config.read("../config/"+args.dataset+".conf")

    print_config(config, config["file"]["log"])

    parser.add_argument("--data_path", type=str, default=config["file"]["data_path"])
    parser.add_argument("--data_name", type=str, default=config["file"]["data_name"])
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

    # load data
    if args.dataset == "PEMS08":
        (
            trainset_loader,
            valset_loader,
            testset_loader,
            scaler,
        ) = get_dataloaders_from_index_data(
            args.data_path, args.data_name,
            tod=True,
            dow=True,
            batch_size=args.batch_size,
            log=args.log
        )
    elif args.dataset in ["SD", "GBA", "GLA", "CA", "CAD3", "CAD5"]:
        '''
        (
            trainset_loader,
            valset_loader,
            testset_loader,
            scaler,
        ) = get_dataloaders(
            args.data_path, args.data_name,
            todnum=args.tod, in_dim=args.in_dim, out_dim=args.out_dim,
            batch_size=args.batch_size, train_ratio=args.train_ratio, val_ratio=args.val_ratio,
            feature_num=args.feature_num,
            log=args.log
        )
        '''
        (
            data, x_train_index, y_train_index, 
            x_val_index, y_val_index,
            x_test_index, y_test_index, 
            scaler,train_size, val_size, test_size
        ) = get_data_with_index(
            args.data_path, args.data_name,
            todnum=args.tod, in_dim=args.in_dim, out_dim=args.out_dim,
            batch_size=args.batch_size, train_ratio=args.train_ratio, val_ratio=args.val_ratio,
            feature_num=args.feature_num,
            log=args.log
        )

    else:
        print("Dataset not exist")
        exit()

    if not args.test_only:
        print_log(log=args.log)
        if args.fine_tuning:
            if args.model_path == "":
                print("Error : Need pre-trained model to fine-tune")
                exit()
            training_mode = "f"
        else:
            training_mode = "p"
            
        
        train(args, args.random_seed, model_path=args.model_path, training_mode=training_mode)
        
    else:
        if args.fine_tuning:
            training_mode = "f"
        else:
            training_mode = "p"
        print("Start testing...")
        
        test(args=args, model_path=args.model_path, training_mode=training_mode)
        print("End testing.")

    

