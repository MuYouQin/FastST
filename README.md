# 这是本科毕业设计源码
# This is a source code of undergraduate thesis

## 文件结构：（数据集名字以XXX替代）
#### /data/XXX
存储数据集，本实验单场景预测数据采用PatchSTG论文中数据，下载路径见PatchSTG项目的readme.md文件，跨城市泛化数据未上传，后续补充
#### /config
存储配置文件，每个数据集各一个XXX.conf
#### /garage/XXX
存储模型训练权值，其中/garage/XXX/perma为手动移动的预训练权值
#### /img/XXX
存储训练过程的loss.csv和3、6、12步的原始值与预测值，以及对应的图片形式图表
#### /lib
存储调用的函数（如数据预处理函数和损失函数等）
#### /log
存储日志文件，每个数据集一个XXX.log
#### /model
存储模型类以及训练函数，其中：
my_model.py，单场景预测模型
model_lora.py，跨城市泛化模型

main.py，单场景预测主函数
pretrain.py，跨城市预测预训练函数
fine_train.py，跨城市预测泛化函数

## 训练方法
均在/model文件夹下输入指令，假设数据集XXX，cuda号N，随机数种子SEED

单场景预测调用：
python main.py -g cuda:N -d XXX -s SEED

单场景预测（仅测试，权值路径PATH）：
python main.py -g cuda:N -d XXX --test_only -p PATH

跨城市预训练：
python pretrain.py -g cuda:N -s SEED

跨城市泛化（预训练权值路径PATH）：
python fine_train.py -g cuda:N -d XXX -s SEED -p PATH






