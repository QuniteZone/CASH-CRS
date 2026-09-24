{
  "ref": "agileteam/py-t1-4-expected-questions",
  "title": "[py] T1-4. 왜도와 첨도 구하기 (로그스케일) Expected Questions",
  "author": "Kim Tae Heon",
  "source": "# 라이브러리 및 데이터 불러오기\n# 'SalePrice'컬럼 왜도와 첨도계산 \n# 'SalePrice'컬럼 로그변환\n# 'SalePrice'컬럼 왜도와 첨도계산 \n# 모두 더한 다음 출력\n# 라이브러리 불러오기\nimport pandas as pd\nimport numpy as np\n# 데이터 불러오기\ndf = pd.read_csv(\"../input/house-prices-advanced-regression-techniques/train.csv\")\ndf['SalePrice'].head()\n# EDA (시험에서는 시각화 불가)\ndf['SalePrice'].hist()\n# 'SalePrice'컬럼 왜도와 첨도계산\ns1 = df['SalePrice'].skew()\nk1 = df['SalePrice'].kurt()\nprint(\"왜도:\" ,s1)\nprint(\"첨도:\" ,k1)\n# 'SalePrice'컬럼 로그변환\ndf['SalePrice'] = np.log1p(df['SalePrice'])\n# EDA (시험에서는 시각화 불가)\ndf['SalePrice'].hist()\n# 'SalePrice'컬럼 왜도와 첨도계산\ns2 = df['SalePrice'].skew()\nk2 = df['SalePrice'].kurt()\nprint(\"왜도:\" ,s2)\nprint(\"첨도:\" ,k2)\n# 모두 더한 다음 출력\nprint(round(s1+s2+k1+k2,2))\n"
}