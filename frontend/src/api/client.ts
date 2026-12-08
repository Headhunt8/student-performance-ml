import axios from 'axios';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "https://student-performance-ml-kf1t.onrender.com";

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 120000,
  headers: { 'Content-Type': 'application/json' },
});

export interface PredictionRequest {
  subject: 'math' | 'portuguese';
  config: 'A' | 'B';
  school: 'GP' | 'MS';
  sex: 'F' | 'M';
  age: number;
  address: 'U' | 'R';
  famsize: 'LE3' | 'GT3';
  Pstatus: 'A' | 'T';
  Medu: number;
  Fedu: number;
  Mjob: 'teacher' | 'health' | 'services' | 'at_home' | 'other';
  Fjob: 'teacher' | 'health' | 'services' | 'at_home' | 'other';
  reason: 'home' | 'reputation' | 'course' | 'other';
  guardian: 'mother' | 'father' | 'other';
  traveltime: number;
  studytime: number;
  failures: number;
  schoolsup: 'yes' | 'no';
  famsup: 'yes' | 'no';
  paid: 'yes' | 'no';
  activities: 'yes' | 'no';
  nursery: 'yes' | 'no';
  higher: 'yes' | 'no';
  internet: 'yes' | 'no';
  romantic: 'yes' | 'no';
  famrel: number;
  freetime: number;
  goout: number;
  Dalc: number;
  Walc: number;
  health: number;
  absences: number;
  G1?: number;
  G2?: number;
}

export interface PredictionResponse {
  subject: string;
  config: string;
  predicted_grade: number;
  model_name: string;
  note: string;
}

export interface ModelInfo {
  subject: string;
  config: string;
  model_type: string;
  model_source: string;
  performance: {
    test_r2: number;
    test_mae: number;
    test_rmse: number;
  };
}

export interface ModelsResponse {
  available_models: ModelInfo[];
  subjects: string[];
  configurations: {
    A: string;
    B: string;
  };
}

export interface HealthResponse {
  status: string;
  version: string;
}

export const checkHealth = async (): Promise<HealthResponse> => {
  const response = await apiClient.get<HealthResponse>('/health');
  return response.data;
};

export const getModels = async (): Promise<ModelsResponse> => {
  const response = await apiClient.get<ModelsResponse>('/models');
  return response.data;
};

export const predictGrade = async (
  data: PredictionRequest
): Promise<PredictionResponse> => {
  const response = await apiClient.post<PredictionResponse>('/predict', data);
  return response.data;
};
