import torch

def main():
    print("代码同步成功！")
    print(f"PyTorch 版本: {torch.__version__}")
    print(f"CUDA 是否可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"当前 GPU 型号: {torch.cuda.get_device_name(0)}")
        x = torch.randn(1024, 1024, device="cuda")
        print(f"GPU 张量计算测试通过: {x.sum().item():.2f}")

if __name__ == "__main__":
    main()
