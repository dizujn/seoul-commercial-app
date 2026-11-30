# 서울 상권 비교 분석기

## 바로 실행 (전처리 완료 데이터 포함)

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 폴더 구조

```text
app.py                      대시보드
preprocess.ipynb            원본 → 분석 데이터 전처리 (실행 로그 포함)
requirements.txt
data/
  data_dong.csv             행정동 × 분기 (9,350행)
  data_industry.csv         행정동 × 분기 × 업종 (775,084행)
  dong_boundary.geojson     행정동 경계 425개 (EPSG:4326)
  raw/                      ← 전처리를 다시 돌릴 때 원본 CSV와 BND_ADM_DONG_PG.* 를 넣는 곳
```

## 전처리 다시 실행하기

1. `data/raw/`에 서울 열린데이터광장 상권분석서비스 CSV(점포·추정매출·길단위인구·소비·상권변화지표 – 행정동)와
   SGIS 행정동 경계 `BND_ADM_DONG_PG.shp/.shx/.dbf/.prj/.cpg`를 넣습니다. 파일명은 바꿔도 됩니다(컬럼으로 종류를 판별).
2. `jupyter notebook preprocess.ipynb` 실행 후 위에서부터 모두 실행합니다.
