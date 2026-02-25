import torch

print(f"파이토치 버전: {torch.__version__}")

# 맥북 GPU(MPS) 사용 가능 여부 확인
if torch.backends.mps.is_available():
    mps_device = torch.device("mps")
    print("성공: 맥북의 GPU(MPS)를 사용할 수 있습니다! 🚀")
else:
    print("안내: 현재 CPU로 동작합니다.")

# 간단한 연산 테스트
x = torch.ones(5, device="mps" if torch.backends.mps.is_available() else "cpu")
print(f"테스트 텐서 위치: {x.device}")