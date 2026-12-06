// One place for how each test is named and described in the UI.
// `key` is the upload slot, `resultKey` is the key in the API's individual_cnn_predictions.
export const TESTS = [
  {
    key: 'ecg',
    resultKey: 'ecg',
    title: 'ECG',
    detail: '12-lead printout, scan or photo',
    model: 'ConvNeXt-Tiny v3',
    trainedOn: 'PTB-XL ECG images (GenECG), 5 diagnostic classes',
    accept: 'image/*',
  },
  {
    key: 'xray',
    resultKey: 'xray',
    title: 'Chest X-ray',
    detail: 'PA or AP chest radiograph',
    model: 'DenseNet121',
    trainedOn: 'NIH ChestX-ray14, multi-label',
    accept: 'image/*',
  },
  {
    key: 'skin',
    resultKey: 'dermoscopy',
    title: 'Dermoscopy',
    detail: 'Close-up image of a skin lesion',
    model: 'ResNet18 v2',
    trainedOn: 'HAM10000 (full, lesion-level split), 7 lesion classes',
    accept: 'image/*',
  },
  {
    key: 'blood',
    resultKey: 'lab_values',
    title: 'Blood count (CBC)',
    detail: 'Lab report as PDF or photo',
    model: 'OCR + structured extraction',
    trainedOn: 'Tesseract OCR, values checked against reference ranges',
    accept: '.pdf,image/*',
  },
];

export const EMPTY_SLOTS = { ecg: null, xray: null, skin: null, blood: null };

// Demo cases with all four inputs. Files live in public/samples/<id>/; sources and licences are listed in
// public/samples/CREDITS.md. The images come from different people: a sample is a demo combination, not a patient.
const file = (id, name, type) => ({ path: `/samples/${id}/${name}`, name, type });
export const SAMPLES = [
  {
    id: 'sample1',
    name: 'Sample 1',
    summary: 'Cardiac: ECG myocardial infarction, enlarged heart on X-ray, benign mole, mild blood-count changes',
    sources: 'Project test files; blood report synthetic',
    files: {
      ecg: file('sample1', 'ecg.jpg', 'image/jpeg'),
      xray: file('sample1', 'xray.jpeg', 'image/jpeg'),
      skin: file('sample1', 'skin.jpeg', 'image/jpeg'),
      blood: file('sample1', 'cbc-report-format.pdf', 'application/pdf'),
    },
  },
  {
    id: 'sample2',
    name: 'Sample 2',
    summary: 'Conduction and skin cancer: right bundle branch block on ECG, basal cell carcinoma, normal chest X-ray, infection pattern on blood count',
    sources: 'Wikimedia Commons, ISIC Archive (BCN20000); blood report synthetic',
    files: {
      ecg: file('sample2', 'ecg_rbbb.jpg', 'image/jpeg'),
      xray: file('sample2', 'xray_normal.jpg', 'image/jpeg'),
      skin: file('sample2', 'skin_bcc.jpg', 'image/jpeg'),
      blood: file('sample2', 'cbc_infection.png', 'image/png'),
    },
  },
  {
    id: 'sample3',
    name: 'Sample 3',
    summary: 'Heart strain: left ventricular hypertrophy on ECG, normal chest X-ray, benign mole, high red-cell counts on blood count',
    sources: 'Wikimedia Commons, ISIC Archive (BCN20000); blood report synthetic',
    files: {
      ecg: file('sample3', 'ecg_lvh.jpg', 'image/jpeg'),
      xray: file('sample3', 'xray_normal.jpg', 'image/jpeg'),
      skin: file('sample3', 'skin_nevus.jpg', 'image/jpeg'),
      blood: file('sample3', 'cbc_polycythemia.png', 'image/png'),
    },
  },
];

/** Calibrated probability when available, otherwise the raw one. */
export const probOf = (f) => (f?.calibrated_probability ?? f?.probability ?? 0);

export const pct = (p, digits = 1) => `${(Number(p || 0) * 100).toFixed(digits)}%`;

export const formatBytes = (n) =>
  n < 1024 * 1024 ? `${(n / 1024).toFixed(0)} KB` : `${(n / 1024 / 1024).toFixed(1)} MB`;

export const TIER_LABEL = { detected: 'Detected', watchlist: 'Watch-list', unlikely: 'Unlikely' };
