// Korean interface. Keys are the English strings, so English needs no table and stays exactly as before.
// Language: &lang=ko / &lang=en in the address, else the browser's language; the header button switches it.

const KO = {
  // static page (index.html, data-i18n)
  'Loading…': '불러오는 중…',
  'Controls': '설정',
  'Showcase': '대표 장면',
  'Research simulation only. Do not use for rescue decisions.': '연구용 시뮬레이션입니다. 실제 구조 판단에 사용하지 마세요.',
  'All test photos': '전체 테스트 사진',
  'Sort': '정렬',
  'by photo id': '사진 번호순',
  'most houses cut off': '고립 가구 많은 순',
  'most disagreements': '불일치 많은 순',
  'lowest mean IoU': '평균 IoU 낮은 순',
  'Copy scene link': '장면 링크 복사',
  // your own photo: the small model runs in this browser
  'Your photo': '내 사진', 'Try your own drone photo': '내 드론 사진으로 해 보기',
  'A small model runs in this browser: the photo never leaves your computer (first use downloads 27 MB).':
    '작은 모델이 이 브라우저에서 실행됩니다: 사진은 컴퓨터 밖으로 나가지 않습니다 (처음 사용할 때 27 MB를 내려받습니다).',
  'portrait photo rotated to landscape': '세로 사진을 가로로 회전', 'cropped to the centre': '가운데를 잘라냄',
  'small photo upscaled: expect a blurrier map': '작은 사진을 확대함: 지도가 더 흐릴 수 있음',
  'Preparing the photo…': '사진 준비 중…', 'Loading the model (first use: 27 MB)…': '모델 불러오는 중 (처음: 27 MB)…',
  'Mapping the photo in this browser…': '이 브라우저에서 사진 지도 만드는 중…',
  'The photo could not be mapped': '사진 지도를 만들지 못했습니다',
  'Map': '지도',
  'Prediction': '예측',
  'Labelled map': '라벨 지도',
  'Swipe': '비교',
  'Classes': '클래스',
  'Water probability': '물 확률',
  'Overlay': '오버레이',
  'House status': '가구 상태',
  'Disagreements with the labelled map': '라벨 지도와의 불일치',
  'Entry points': '진입 지점',
  'Risk-aware truck (avoid likely water)': '위험 회피 트럭 (물 가능성 지역 회피)',
  'Colour-blind palette': '색각 이상 팔레트',
  'Houses': '가구',
  'Download house list (CSV)': '가구 목록 내려받기 (CSV)',
  'Entry point': '진입 지점',
  'Rescue team enters:': '구조대 진입:',
  'Choose on map': '지도에서 선택',
  'Auto': '자동',
  'Legend': '범례',
  'Truck predicted under both settings': '두 설정 모두 트럭 접근 예측',
  'Truck predicted under the normal setting only': '일반 설정에서만 트럭 접근 예측',
  'Boat needed': '보트 필요',
  'Last stretch on foot': '마지막 구간 도보',
  'No route found': '경로 없음',
  'Truck': '트럭', 'Boat': '보트', 'Foot': '도보',
  'Route on the other map, when they disagree': '두 지도가 다를 때 다른 지도의 경로',
  'Entry point (truck or boat)': '진입 지점 (트럭 또는 보트)',
  'About': '소개',
  'Previous photo': '이전 사진', 'Next photo': '다음 사진', 'Dataset': '데이터셋', 'Sort the test photos': '테스트 사진 정렬',
  'Test photos': '테스트 사진', 'Map source': '지도 종류', 'Overlay opacity': '오버레이 불투명도',
  'Houses in this photo: arrow keys to move, Enter to simulate a route': '이 사진의 가구: 화살표 키로 이동, Enter로 경로 시뮬레이션',
  'Drone photo with flood map': '침수 지도가 표시된 드론 사진',
  'Drag to compare the prediction and the labelled map': '끌어서 예측과 라벨 지도 비교',
  'The same router on the human labels': '사람이 만든 라벨에 같은 경로 탐색기를 적용한 결과',
  "The model's water probability per cell (prediction only)": '셀별 모델의 물 확률 (예측만)',
  'Every house of this photo with its status, tier, minutes and metres per mode (prediction; labelled map alongside)':
    '이 사진의 모든 가구: 상태, 신뢰 등급, 소요 시간(분), 수단별 거리(m) (예측; 라벨 지도 함께)',
  'About text': `두 데이터셋 모두 <b>Chameleon</b>으로 열립니다. 모델을 전환하면 <b>DeepLabV3 앙상블</b>(ResNet-50 3개와 뒤집은
    영상)을 볼 수 있습니다. 두 모델은 같은 사진(FloodNet 50장, RescueNet 20장)으로 다섯 클래스를 학습하고 데이터셋별 검증 사진
    30장으로 임계값을 조정했습니다. 저장된 장면의 가구와 자동 진입 지점은 사람이 만든 라벨에서 가져옵니다. 라벨 지도는 같은 경로 탐색기를 라벨에 적용한
    결과이며 실제 접근 가능 여부를 보장하지 않습니다.`,
  'About confidence': `4×4픽셀 격자에서 트럭, 보트, 도보 이동을 시뮬레이션합니다. 도로 밖에서 트럭이 지날 수 있는 물 확률 기준은 FloodNet 30% 미만(보수적
    설정 5% 미만), RescueNet 20% 미만(보수적 설정 15% 미만)입니다. 두 설정 모두 트럭 접근을 예측하면 신뢰도가 높은 등급으로
    분류합니다. FloodNet 테스트 사진 100장에서 이 등급의 가구 중 Chameleon은 208곳 중 208곳, DeepLabV3는 361곳 중
    359곳이 라벨 지도의 결과와 일치했습니다. 시간과 거리는 추정치입니다.`,
  'About numbers': `FloodNet 테스트 사진 전체 448장에서 평균 IoU는 Chameleon 0.507, DeepLabV3 0.617입니다. 트럭 접근이 가능하다고
    예측한 가구 중 라벨 지도와 다른 비율은 각각 11.1%, 6.8%입니다. FloodNet 2단계 연구에서는 기존 검증 사진 30장과 추가 100장으로
    경로 기준과 모델 조합을 선택했습니다. RescueNet 테스트 사진 100장에서 평균 IoU는 각각 0.421, 0.373입니다.`,
  'About upload': `내 사진은 이 브라우저 안에서만 처리됩니다. LR-ASPP-MobileNetV3가 지도, 가구, 진입 지점을 추정합니다. 라벨이 있는 FloodNet
    사진 50장과 DeepLabV3가 라벨을 예측한 사진 1,395장으로 학습했습니다. 임계값 조정 후 전체 테스트 평균 IoU는 0.601입니다. 내
    사진은 링크로 공유할 수 없습니다.`,
  'Source code on GitHub': 'GitHub의 소스 코드',
  'About source': `소스 코드, 평가 데이터 분할, 모든 수치의 측정 방법:
    <a href="https://github.com/MarlenMM/rescue-router" target="_blank" rel="noopener">github.com/MarlenMM/rescue-router</a>.
    연구용 시연이며 실제 구조 작전의 결정 도구가 아닙니다.`,
  'About browse': `데이터셋마다 테스트 사진 100장을 볼 수 있습니다. 주황색 숫자는 트럭 접근이 어렵다고 예측한 가구 수이며, 분홍색 점은 라벨 지도와 차이가 있는
    장면입니다. 저장된 장면의 링크에는 사진, 모델, 가구, 진입 지점, 지도 모드, 레이어, 트럭 위험 설정이 포함됩니다. 불투명도, 표시 아이콘의
    가시성, 확대 수준, 비교선 위치는 저장되지 않습니다.`,
  // dynamic (app.js)
  'truck': '트럭', 'boat': '보트', 'on foot': '도보', 'no route': '경로 없음',
  'Truck route on this map': '이 지도의 트럭 경로', 'Truck access predicted under both routing settings.': '두 경로 설정 모두 트럭 접근이 가능하다고 예측합니다.',
  'Boat needed': '보트 필요', 'No route found on this map': '이 지도에서 경로를 찾지 못했습니다',
  'Truck access predicted under the normal setting only.': '일반 설정에서만 트럭 접근이 가능하다고 예측합니다.',
  'truck, check first': '트럭, 먼저 확인', 'truck (both settings)': '트럭 (두 설정 모두)',
  'flooded building': '침수 건물', 'dry building': '미침수 건물', 'intact building': '온전한 건물', 'damaged building': '피해 건물',
  'Unreachable by road': '도로로 도달 불가', 'houses': '가구', 'by boat': '보트', 'no route ': '경로 없음',
  'more look truck-reachable: check first': '가구는 트럭 가능해 보임: 먼저 확인',
  'more looks truck-reachable: check first': '가구는 트럭 가능해 보임: 먼저 확인',
  'No houses in this photo': '이 사진에는 가구가 없습니다', 'Try the next photo: › (or the N key).': '다음 사진을 보세요: › (또는 N 키).',
  'No entry point in this photo: choose one': '이 사진에는 진입 지점이 없습니다: 직접 고르세요',
  'Tap a house to simulate a route.': '가구를 눌러 경로를 시뮬레이션하세요.',
  'Tap where the rescue team enters (road, yard or water).': '구조대가 진입할 곳을 누르세요 (도로, 마당 또는 물).',
  'That is a building: tap a road, a yard or water.': '건물입니다: 도로, 마당 또는 물을 누르세요.',
  'truck stops at': '트럭 정차 지점', 'point': '곳', 'points': '곳',
  'No truck, boat or walking route from the entry point on this map.': '이 지도에서는 진입 지점에서 트럭, 보트, 도보 경로가 없습니다.',
  'at the entry point': '진입 지점',
  'Link copied': '링크 복사됨', 'Copy the address bar': '주소창을 복사하세요',
  'House': '가구', 'Predicted': '예측', 'Label': '라벨',
  'risk-aware truck': '위험 회피 트럭', 'shortest truck': '최단 트럭',
  'road clear': '통행 가능 도로', 'road flooded': '침수 도로', 'building flooded': '침수 건물', 'building dry': '미침수 건물',
  'road blocked': '막힌 도로', 'building intact': '온전한 건물', 'building damaged': '피해 건물', 'water': '물',
  'Hurricane Harvey, Texas 2017': '허리케인 하비, 텍사스 2017', 'Hurricane Michael, Florida 2018': '허리케인 마이클, 플로리다 2018',
  'Route cost': '경로 비용', 'cells': '셀', 'no steps': '이동 없음',
  'Previous photo (P)': '이전 사진 (P)', 'Next photo (N)': '다음 사진 (N)',
  'Prediction and labelled map disagree': '예측과 라벨 지도가 다름',
  'Print briefing (map + house list)': '브리핑 인쇄 (지도 + 가구 목록)',
  'Print the map, route and predicted house list. Page count varies by scene.': '지도, 경로, 예측 가구 목록을 인쇄합니다. 장면에 따라 페이지 수가 달라집니다.',
  'No houses in this photo.': '이 사진에는 가구가 없습니다.',
  'Truck stops': '트럭 정차', 'boat launch': '보트 출발', 'walk-on point': '도보 출발',
  // model switch
  'Model': '모델',
  'Chameleon: few-shot generalist with 30 validation photos for threshold tuning': 'Chameleon: 퓨샷 범용 모델, 임계값 조정용 검증 사진 30장 추가',
  'DeepLabV3-ResNet50 fine-tuned on the same labelled photos (same-budget baseline)': '같은 라벨 사진으로 미세 조정한 DeepLabV3-ResNet50 (같은 예산 기준 모델)',
  'DeepLabV3 ensemble fine-tuned on the same labelled photos (thresholds tuned on the same 30 photos)':
    '같은 라벨 사진으로 미세 조정한 DeepLabV3 앙상블 (같은 조정용 사진 30장으로 임계값 조정)',
  'Not available for this photo': '이 사진에는 아직 없음',
  'models disagree most': '두 모델이 가장 다른 순',
  // printed dispatch plan
  'Simulated routes': '모의 경로', 'Truck to the door': '트럭으로 집 앞까지', 'Truck stop': '트럭 정차',
  'No route from the entry point': '진입 지점에서 경로 없음',
};

const params = () => new URLSearchParams(location.hash.slice(1));

export const DEFAULT_LANG = (navigator.language || '').toLowerCase().startsWith('ko') ? 'ko' : 'en';
export let LANG = ['en', 'ko'].includes(params().get('lang')) ? params().get('lang') : DEFAULT_LANG;

export function t(s) {
  return LANG === 'ko' && KO[s] !== undefined ? KO[s] : s;
}

export function setLang(lang) {
  LANG = lang;
  document.documentElement.lang = lang;
  applyStatic();
}

/** translate the static page: data-i18n (text), data-i18n-html (HTML), data-i18n-attr="attr:key|attr:key" */
export function applyStatic() {
  for (const el of document.querySelectorAll('[data-i18n]')) {
    el.dataset.en ??= el.textContent;
    el.textContent = t(el.dataset.en);
  }
  for (const el of document.querySelectorAll('[data-i18n-html]')) {
    el.dataset.en ??= el.innerHTML;
    el.innerHTML = LANG === 'ko' && KO[el.dataset.i18nHtml] ? KO[el.dataset.i18nHtml] : el.dataset.en;
  }
  for (const el of document.querySelectorAll('[data-i18n-attr]')) {
    for (const pair of el.dataset.i18nAttr.split('|')) {
      const attr = pair.split(':')[0];
      const key = `en_${attr.replace(/-/g, '_')}`;
      el.dataset[key] ??= el.getAttribute(attr) || '';
      el.setAttribute(attr, t(el.dataset[key]));
    }
  }
}
