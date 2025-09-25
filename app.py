import io
import json
from typing import List


import matplotlib.pyplot as plt
import numpy as np
import requests
import torch
from torch import nn


BASE_URL = 'https://www.ccxp.nthu.edu.tw/ccxp/INQUIRE/'


def split(raw_img: np.ndarray, digits: int = 6) -> List[np.ndarray]:
    max_valid_w = 100
    raw_img = raw_img[:, :max_valid_w, :]
    h, w, c = raw_img.shape
    w_per_digit = w // digits
    split_points = list(range(0, w, w_per_digit))

    return [raw_img[:, split_points[i]:split_points[i + 1]]
            for i in range(digits)]


def load_tiny_net(ckpt_path: str):
    tiny_net = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.Conv2d(16, 16, kernel_size=3, stride=2, padding=1),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(2),
        nn.Flatten(),
        nn.Linear(64, 10)
    )


    tiny_net.load_state_dict(torch.load(ckpt_path, map_location=torch.device('cpu')))
    tiny_net.eval()
    return tiny_net


def decaptcha_from_img(raw_img, model):
    img_patches = split(raw_img[..., :3])

    digits = []
    for img in img_patches:
        predict = model(torch.tensor(img[np.newaxis]).permute(0, 3, 1, 2))
        digits.append(str(predict.argmax(dim=1).item()))
        
    return ''.join(digits)



tiny_net = load_tiny_net('model/tiny_net.pt')


def lambda_handler(event, context):
    """Sample pure Lambda function

    Parameters
    ----------
    event: dict, required
        API Gateway Lambda Proxy Input Format

        Event doc: https://docs.aws.amazon.com/apigateway/latest/developerguide/set-up-lambda-proxy-integrations.html#api-gateway-simple-proxy-for-lambda-input-format

    context: object, required
        Lambda Context runtime methods and attributes

        Context doc: https://docs.aws.amazon.com/lambda/latest/dg/python-context-object.html

    Returns
    ------
    API Gateway Lambda Proxy Output Format: dict

        Return doc: https://docs.aws.amazon.com/apigateway/latest/developerguide/set-up-lambda-proxy-integrations.html
    """

    body = json.loads(event['body'])

    src = body['src']
    if src == 'hello':
        return {
            "statusCode": 200,
            'headers': {
                'Access-Control-Allow-Headers': 'Content-Type',
                'Access-Control-Allow-Origin': 'https://www.ccxp.nthu.edu.tw/',
                'Access-Control-Allow-Methods': 'OPTIONS,POST,GET'
            },
        }

    
    f = io.BytesIO(bytes(body['img']))
    img = plt.imread(f)

    answer = decaptcha_from_img(img, tiny_net)

    return {
        "statusCode": 200,
        "body": json.dumps({
            "answer": answer,
        }),
        'headers': {
            'Access-Control-Allow-Headers': 'Content-Type',
            'Access-Control-Allow-Origin': 'https://www.ccxp.nthu.edu.tw/',
            'Access-Control-Allow-Methods': 'OPTIONS,POST,GET'
        },
    }
