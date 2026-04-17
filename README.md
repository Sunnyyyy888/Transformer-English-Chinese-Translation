# Transformer English-Chinese Translation Model
Course Assignment | English-Chinese translation model implemented with PyTorch

## Project Introduction
This project is a course assignment that implements an English-to-Chinese translation model based on the Transformer architecture using PyTorch. It includes a complete pipeline of data loading, model training, loss visualization, and translation inference, ensuring stable training and reliable translation output.

## Features
- Translates English sentences into Chinese accurately
- Supports common daily English sentences (e.g., "I love you" → "我爱你")
- Stable training process with continuously decreasing loss
- Reliable translation output without repetitive characters or garbled text
- Loss curve visualization to intuitively show training effects

## Runtime Environment
- Python 3.x (recommended: 3.8+)
- PyTorch (recommended: 1.10+)
- Matplotlib (for loss curve visualization)

## How to Run
1. Ensure all required environments are installed
2. Place the dataset file (`data.txt`) in the same directory as `main.py`
3. Run the following command in the terminal:
```bash
python main.py
```
4. After training, the loss curve will be automatically displayed and saved as `loss_curve.png`
5. The translation results of 10 test sentences will be printed in the terminal

## Demo Results
| English Sentence       | Chinese Translation |
|------------------------|---------------------|
| I love you             | 我爱你              |
| I miss you             | 我想你              |
| I'm tired              | 我累了              |
| It's cold              | 天冷了              |
| It's raining           | 下雨了              |
| My name is Jack        | 我叫杰克            |
| I'm thirsty            | 我渴了              |
| How much is it         | 多少钱              |
| It's not important     | 不重要              |
| I will be back soon    | 我很快回来          |

## Notes
- The dataset file (`data.txt`) must be encoded in UTF-8 to avoid garbled text
- The training process takes about 3-5 minutes (CPU environment)
- If the translation result is abnormal, check whether the dataset path is correct
- The model uses a simplified Transformer architecture, suitable for course assignment requirements