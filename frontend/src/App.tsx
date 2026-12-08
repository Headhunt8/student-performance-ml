import { useEffect, useState, type FormEvent } from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import {
  getModels,
  predictGrade,
  type ModelsResponse,
  type PredictionRequest,
  type PredictionResponse,
} from './api/client';
import './App.css';

type Subject = 'math' | 'portuguese';
type Config = 'A' | 'B';
type ApiStatus = 'checking' | 'connected' | 'error';

type FormValues = {
  school: string;
  sex: string;
  age: number;
  address: string;
  famsize: string;
  Pstatus: string;
  Medu: number;
  Fedu: number;
  Mjob: string;
  Fjob: string;
  reason: string;
  guardian: string;
  traveltime: number;
  studytime: number;
  failures: number;
  schoolsup: string;
  famsup: string;
  paid: string;
  activities: string;
  nursery: string;
  higher: string;
  internet: string;
  romantic: string;
  famrel: number;
  freetime: number;
  goout: number;
  Dalc: number;
  Walc: number;
  health: number;
  absences: number;
  G1: number;
  G2: number;
};

type FormKey = keyof FormValues;
type Choice = { value: string; label: string };
type FieldSpec = {
  key: FormKey;
  label: string;
  type: 'select' | 'number';
  options?: Choice[];
  min?: number;
  max?: number;
  hint?: string;
};

const initialForm: FormValues = {
  school: 'GP',
  sex: 'F',
  age: 17,
  address: 'U',
  famsize: 'GT3',
  Pstatus: 'T',
  Medu: 3,
  Fedu: 2,
  Mjob: 'services',
  Fjob: 'other',
  reason: 'course',
  guardian: 'mother',
  traveltime: 2,
  studytime: 2,
  failures: 0,
  schoolsup: 'no',
  famsup: 'yes',
  paid: 'no',
  activities: 'yes',
  nursery: 'yes',
  higher: 'yes',
  internet: 'yes',
  romantic: 'no',
  famrel: 4,
  freetime: 3,
  goout: 3,
  Dalc: 1,
  Walc: 2,
  health: 4,
  absences: 4,
  G1: 12,
  G2: 13,
};

const yesNo: Choice[] = [
  { value: 'yes', label: 'Yes' },
  { value: 'no', label: 'No' },
];

const jobs: Choice[] = [
  { value: 'teacher', label: 'Teacher' },
  { value: 'health', label: 'Healthcare' },
  { value: 'services', label: 'Services' },
  { value: 'at_home', label: 'At home' },
  { value: 'other', label: 'Other' },
];

const fieldSections: { title: string; description: string; fields: FieldSpec[] }[] = [
  {
    title: 'Student profile',
    description: 'Basic information about the student and their school.',
    fields: [
      { key: 'school', label: 'School', type: 'select', options: [{ value: 'GP', label: 'Gabriel Pereira (GP)' }, { value: 'MS', label: 'Mousinho da Silveira (MS)' }] },
      { key: 'sex', label: 'Sex', type: 'select', options: [{ value: 'F', label: 'Female' }, { value: 'M', label: 'Male' }] },
      { key: 'age', label: 'Age', type: 'number', min: 15, max: 22 },
      { key: 'address', label: 'Home area', type: 'select', options: [{ value: 'U', label: 'Urban' }, { value: 'R', label: 'Rural' }] },
      { key: 'famsize', label: 'Family size', type: 'select', options: [{ value: 'LE3', label: '3 or fewer' }, { value: 'GT3', label: 'More than 3' }] },
      { key: 'Pstatus', label: 'Parents living together?', type: 'select', options: [{ value: 'T', label: 'Together' }, { value: 'A', label: 'Apart' }] },
    ],
  },
  {
    title: 'Family background',
    description: 'Family education, occupation and support.',
    fields: [
      { key: 'Medu', label: "Mother's education", type: 'number', min: 0, max: 4, hint: '0 = none · 4 = higher education' },
      { key: 'Fedu', label: "Father's education", type: 'number', min: 0, max: 4, hint: '0 = none · 4 = higher education' },
      { key: 'Mjob', label: "Mother's occupation", type: 'select', options: jobs },
      { key: 'Fjob', label: "Father's occupation", type: 'select', options: jobs },
      { key: 'reason', label: 'Reason for choosing school', type: 'select', options: [{ value: 'home', label: 'Close to home' }, { value: 'reputation', label: 'Reputation' }, { value: 'course', label: 'Course preference' }, { value: 'other', label: 'Other' }] },
      { key: 'guardian', label: 'Primary guardian', type: 'select', options: [{ value: 'mother', label: 'Mother' }, { value: 'father', label: 'Father' }, { value: 'other', label: 'Other' }] },
      { key: 'famrel', label: 'Family relationship quality', type: 'number', min: 1, max: 5, hint: '1 = very poor · 5 = excellent' },
      { key: 'famsup', label: 'Family educational support', type: 'select', options: yesNo },
    ],
  },
  {
    title: 'Academic habits',
    description: 'Study patterns, school support and academic history.',
    fields: [
      { key: 'studytime', label: 'Weekly study time', type: 'number', min: 1, max: 4, hint: '1 = under 2 hours · 4 = over 10 hours' },
      { key: 'traveltime', label: 'Travel time to school', type: 'number', min: 1, max: 4, hint: '1 = under 15 minutes · 4 = over 1 hour' },
      { key: 'failures', label: 'Past class failures', type: 'number', min: 0, max: 4 },
      { key: 'schoolsup', label: 'Extra school support', type: 'select', options: yesNo },
      { key: 'paid', label: 'Extra paid classes', type: 'select', options: yesNo },
      { key: 'higher', label: 'Wants higher education', type: 'select', options: yesNo },
      { key: 'absences', label: 'School absences', type: 'number', min: 0, max: 100 },
      { key: 'G1', label: 'First period grade (G1)', type: 'number', min: 0, max: 20, hint: 'Only used in Configuration A.' },
      { key: 'G2', label: 'Second period grade (G2)', type: 'number', min: 0, max: 20, hint: 'Only used in Configuration A.' },
    ],
  },
  {
    title: 'Daily life',
    description: 'Activities, relationships, free time and wellbeing.',
    fields: [
      { key: 'activities', label: 'Extracurricular activities', type: 'select', options: yesNo },
      { key: 'nursery', label: 'Attended nursery school', type: 'select', options: yesNo },
      { key: 'internet', label: 'Internet access at home', type: 'select', options: yesNo },
      { key: 'romantic', label: 'In a romantic relationship', type: 'select', options: yesNo },
      { key: 'freetime', label: 'Free time after school', type: 'number', min: 1, max: 5 },
      { key: 'goout', label: 'Going out with friends', type: 'number', min: 1, max: 5 },
      { key: 'Dalc', label: 'Workday alcohol consumption', type: 'number', min: 1, max: 5 },
      { key: 'Walc', label: 'Weekend alcohol consumption', type: 'number', min: 1, max: 5 },
      { key: 'health', label: 'Current health status', type: 'number', min: 1, max: 5 },
    ],
  },
];

function App() {
  const reduceMotion = useReducedMotion();
  const [apiStatus, setApiStatus] = useState<ApiStatus>('checking');
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [subject, setSubject] = useState<Subject>('math');
  const [config, setConfig] = useState<Config>('A');
  const [form, setForm] = useState<FormValues>(initialForm);
  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    let active = true;

    // The models endpoint is the real frontend integration check.
    // If it succeeds, the backend is connected even if /health is blocked.
    getModels()
      .then((data) => {
        if (active) {
          setModels(data);
          setApiStatus('connected');
        }
      })
      .catch(() => {
        if (active) {
          setModels(null);
          setApiStatus('error');
        }
      });

    return () => {
      active = false;
    };
  }, []);


  const updateField = (key: FormKey, value: string, type: FieldSpec['type']) => {
    setForm((current) => ({
      ...current,
      [key]: type === 'number' ? Number(value) : value,
    }));
    setResult(null);
  };

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setError('');
    setResult(null);

    if (apiStatus !== 'connected') {
      setError('The prediction service is not connected. Check that FastAPI is running on port 8000.');
      return;
    }

    setLoading(true);

    try {
      const { G1, G2, ...studentData } = form;

      const payload = {
        subject,
        config,
        ...studentData,
        ...(config === 'A' ? { G1, G2 } : {}),
      } as PredictionRequest;

      const prediction = await predictGrade(payload);
      setResult(prediction);
    } catch (err) {
      const responseDetail = (
        err as { response?: { data?: { detail?: string } } }
      ).response?.data?.detail;

      setError(
        responseDetail ||
        (err instanceof Error ? err.message : 'Prediction failed. Please try again.')
      );
    } finally {
      setLoading(false);
    }
  };

  const scrollToPrediction = () => {
    document.getElementById('prediction')?.scrollIntoView({
      behavior: reduceMotion ? 'auto' : 'smooth',
    });
  };

  const statusLabel =
    apiStatus === 'connected' ? 'API connected' :
    apiStatus === 'error' ? 'API unavailable' : 'Checking API';

  return (
    <div className="site-shell">
      <header className="topbar">
        <a className="brand" href="#home" aria-label="Student Performance AI home">
          <span className="brand-symbol">S</span>
          <span>STUDENT PERFORMANCE <b>AI</b></span>
        </a>

        <nav className="nav-links">
          <a href="#how-it-works">How it works</a>
          <a href="#performance">Performance</a>
          <a href="#methodology">Methodology</a>
        </nav>

        <div className={`api-indicator ${apiStatus}`}>
          <span className="status-dot" />
          {statusLabel}
        </div>
      </header>

      <main>
        <section className="hero-section" id="home">
          <motion.div
            className="hero-copy"
            initial={reduceMotion ? false : { opacity: 0, y: 24 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.7 }}
          >
            <div className="eyebrow"><span /> AN EDUCATIONAL MACHINE LEARNING EXPERIENCE</div>
            <h1>Understand the student behind the <em>numbers.</em></h1>
            <p className="hero-serif">Predict what comes next.</p>
            <p className="hero-description">
              Explore academic performance through student data and machine learning.
              Understand what previous grades and everyday factors can tell us about
              a student's final result.
            </p>
            <div className="hero-actions">
              <button className="button-primary" onClick={scrollToPrediction}>
                Explore your prediction <span>↗</span>
              </button>
              <a className="button-secondary" href="#how-it-works">Discover how it works</a>
            </div>
            <div className="hero-footnote">
              <span className="tiny-dot" /> FOUR TRAINED MODEL CONFIGURATIONS
            </div>
          </motion.div>

          <motion.div
            className="hero-visual"
            initial={reduceMotion ? false : { opacity: 0, scale: 0.96, y: 18 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            transition={{ duration: 0.8, delay: 0.15 }}
          >
            <div className="visual-orbit orbit-one" />
            <div className="visual-orbit orbit-two" />
            <div className="visual-card main-visual-card">
              <div className="visual-card-top">
                <span>STUDENT INSIGHT</span>
                <span className="visual-live"><i /> LIVE MODEL API</span>
              </div>
              <div className="visual-grade">
                <div>
                  <span className="visual-label">FINAL GRADE</span>
                  <strong>G3</strong>
                </div>
                <div className="visual-grade-mark">/ 20</div>
              </div>
              <div className="visual-lines">
                <span /><span /><span /><span /><span /><span /><span />
              </div>
              <div className="visual-card-bottom">
                <span>DATA → MODEL → INSIGHT</span>
                <span>01 / 04</span>
              </div>
            </div>
            <div className="floating-note note-top">
              <span className="note-icon">↗</span>
              <div><b>Two approaches</b><small>With or without prior grades</small></div>
            </div>
            <div className="floating-note note-bottom">
              <span className="note-icon note-ink">ML</span>
              <div><b>Built on real data</b><small>UCI Student Performance</small></div>
            </div>
            <span className="visual-index">01 — STUDENT PERFORMANCE</span>
          </motion.div>
        </section>

        <section className="intro-strip" id="how-it-works">
          <div>
            <span className="eyebrow">THE PROCESS</span>
            <h2>From student data<br />to meaningful insight.</h2>
          </div>
          <div className="process-grid">
            <article className="process-item">
              <span className="process-number">01</span>
              <h3>Student profile</h3>
              <p>Academic history, family background, study habits and daily-life factors.</p>
            </article>
            <article className="process-item">
              <span className="process-number">02</span>
              <h3>Machine learning</h3>
              <p>Four subject and feature configurations, evaluated on held-out data.</p>
            </article>
            <article className="process-item">
              <span className="process-number">03</span>
              <h3>Grade estimate</h3>
              <p>A predicted final grade on the dataset's 0–20 scale, returned by the API.</p>
            </article>
          </div>
        </section>

        <section className="configuration-section">
          <div className="section-heading">
            <span className="eyebrow">ACADEMIC INTELLIGENCE</span>
            <h2>Two configurations.<br /><em>One goal.</em></h2>
            <p>The system tests two different prediction situations. They do not have the same predictive strength.</p>
          </div>
          <div className="configuration-grid">
            <article className="config-card config-featured">
              <div className="config-card-top"><span>CONFIGURATION A</span><span className="config-badge">WITH PRIOR GRADES</span></div>
              <h3>When previous grades are known.</h3>
              <p>Uses G1 and G2 alongside student information to estimate the final grade.</p>
              <div className="config-metric"><strong>0.82–0.85</strong><span>Test R² across subjects</span></div>
              <div className="config-tags"><span>G1 included</span><span>G2 included</span><span>Stronger results</span></div>
            </article>
            <article className="config-card">
              <div className="config-card-top"><span>CONFIGURATION B</span><span className="config-badge muted-badge">EARLY PREDICTION</span></div>
              <h3>When previous grades are unavailable.</h3>
              <p>Uses demographic, family, social and study-related information without G1 or G2.</p>
              <div className="config-metric"><strong>0.21–0.26</strong><span>Test R² across subjects</span></div>
              <div className="config-tags"><span>No G1/G2</span><span>Earlier estimate</span><span>More uncertainty</span></div>
            </article>
          </div>
        </section>

        <section className="prediction-section" id="prediction">
          <div className="prediction-heading">
            <span className="eyebrow">THE PREDICTION STUDIO</span>
            <h2>Let's understand<br /><em>the student.</em></h2>
            <p>Enter the student profile below. The form sends the information to your FastAPI model service.</p>
            <div className={`connection-banner ${apiStatus}`}>
              <span className="status-dot" />
              {apiStatus === 'connected'
                ? 'Prediction API is connected and ready.'
                : apiStatus === 'error'
                  ? 'API is not responding. Start the FastAPI backend.'
                  : 'Checking the prediction API…'}
            </div>
          </div>

          <div className="prediction-workspace">
            <div className="form-topline">
              <div><span className="eyebrow">01 / CONFIGURE</span><h3>Prediction setup</h3></div>
              <span className="form-step">STUDENT PROFILE · 30 INPUT FIELDS</span>
            </div>

            <div className="choice-row">
              <div className="choice-group">
                <span className="choice-label">SUBJECT</span>
                <div className="segmented-control">
                  <button className={subject === 'math' ? 'selected' : ''} onClick={() => { setSubject('math'); setResult(null); }}>Mathematics</button>
                  <button className={subject === 'portuguese' ? 'selected' : ''} onClick={() => { setSubject('portuguese'); setResult(null); }}>Portuguese</button>
                </div>
              </div>
              <div className="choice-group">
                <span className="choice-label">PREDICTION CONFIGURATION</span>
                <div className="segmented-control">
                  <button className={config === 'A' ? 'selected' : ''} onClick={() => { setConfig('A'); setResult(null); }}>A · With grades</button>
                  <button className={config === 'B' ? 'selected' : ''} onClick={() => { setConfig('B'); setResult(null); }}>B · Without grades</button>
                </div>
              </div>
            </div>

            <div className="config-explanation">
              {config === 'A'
                ? 'Configuration A requires the first and second period grades (G1 and G2).'
                : 'Configuration B does not use G1 or G2. Those fields are removed from the request.'}
            </div>

            <form onSubmit={handleSubmit}>
              {fieldSections.map((section, sectionIndex) => (
                <div className="form-section" key={section.title}>
                  <div className="form-section-heading">
                    <span>{String(sectionIndex + 1).padStart(2, '0')}</span>
                    <div><h4>{section.title}</h4><p>{section.description}</p></div>
                  </div>
                  <div className="fields-grid">
                    {section.fields
                      .filter((field) => config === 'A' || (field.key !== 'G1' && field.key !== 'G2'))
                      .map((field) => (
                        <label className="form-field" key={field.key}>
                          <span>{field.label}{field.key === 'G1' || field.key === 'G2' ? ' *' : ''}</span>
                          {field.type === 'select' ? (
                            <select
                              value={String(form[field.key])}
                              onChange={(event) => updateField(field.key, event.target.value, field.type)}
                            >
                              {field.options?.map((option) => (
                                <option value={option.value} key={option.value}>{option.label}</option>
                              ))}
                            </select>
                          ) : (
                            <input
                              type="number"
                              min={field.min}
                              max={field.max}
                              step="1"
                              required
                              value={String(form[field.key])}
                              onChange={(event) => updateField(field.key, event.target.value, field.type)}
                            />
                          )}
                          {field.hint && <small>{field.hint}</small>}
                        </label>
                      ))}
                  </div>
                </div>
              ))}

              {error && <div className="error-message" role="alert">{error}</div>}

              <div className="form-submit-row">
                <div><b>Ready to generate an estimate?</b><small>All fields are sent to the selected model configuration.</small></div>
                <button className="button-primary submit-button" type="submit" disabled={loading || apiStatus !== 'connected'}>
                  {loading ? 'Generating…' : 'Generate prediction'} <span>↗</span>
                </button>
              </div>
            </form>

            {result && (
              <motion.div
                className="result-panel"
                initial={reduceMotion ? false : { opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.45 }}
                aria-live="polite"
              >
                <div className="result-overline">YOUR PREDICTION · {result.subject.toUpperCase()}</div>
                <div className="result-grade">{result.predicted_grade.toFixed(2)}<span>/ 20</span></div>
                <h3>Estimated final grade</h3>
                <p className="result-model">Model: <b>{result.model_name}</b></p>
                <p className="result-note">{result.note}</p>
                <button className="result-reset" onClick={() => setResult(null)}>Make another prediction ↗</button>
              </motion.div>
            )}
          </div>
        </section>

        <section className="performance-section" id="performance">
          <div className="section-heading">
            <span className="eyebrow">MODEL PERFORMANCE</span>
            <h2>Behind the<br /><em>prediction.</em></h2>
            <p>Evaluation results for the selected models, retrieved from the FastAPI model registry.</p>
          </div>
          <div className="model-grid">
            {models?.available_models?.length ? models.available_models.map((model) => (
              <article className="model-card" key={`${model.subject}-${model.config}`}>
                <div className="model-card-top">
                  <span>{model.subject.toUpperCase()}</span>
                  <span>CONFIG {model.config}</span>
                </div>
                <h3>{model.model_type}</h3>
                <p>{model.model_source}</p>
                <div className="model-metrics">
                  <div><strong>{Number(model.performance.test_r2).toFixed(3)}</strong><small>TEST R²</small></div>
                  <div><strong>{Number(model.performance.test_mae).toFixed(2)}</strong><small>TEST MAE</small></div>
                  <div><strong>{Number(model.performance.test_rmse).toFixed(2)}</strong><small>TEST RMSE</small></div>
                </div>
              </article>
            )) : (
              <div className="models-unavailable">
                {apiStatus === 'connected'
                  ? 'Model performance information is not available from the API response.'
                  : 'Connect the backend to load model performance information.'}
              </div>
            )}
          </div>
          <p className="metric-disclosure">R² describes the variance explained on the test set. MAE and RMSE describe prediction error in grade points. These are model-level evaluation metrics, not individual prediction confidence scores.</p>
        </section>

        <section className="method-section" id="methodology">
          <div className="method-heading">
            <span className="eyebrow">TRANSPARENCY FIRST</span>
            <h2>What you<br /><em>should know.</em></h2>
          </div>
          <div className="method-grid">
            <article><span>01</span><h3>Dataset</h3><p>UCI Student Performance data, containing separate Mathematics and Portuguese student records.</p></article>
            <article><span>02</span><h3>Prediction limits</h3><p>Configuration B has substantially weaker test performance. Treat its individual estimates with caution.</p></article>
            <article><span>03</span><h3>Not a final grade</h3><p>Predictions are educational estimates from historical data. They are not actual grades or guarantees of future performance.</p></article>
          </div>
        </section>
      </main>

      <footer className="site-footer">
        <a className="brand footer-brand" href="#home"><span className="brand-symbol">S</span><span>STUDENT PERFORMANCE <b>AI</b></span></a>
        <span>Built with React, FastAPI and machine learning.</span>
        <a href="#home">Back to top ↑</a>
      </footer>
    </div>
  );
}

export default App;
