import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';

export interface PredictionResponse {
  prediction: string;
  risk_probability: number;
  risk_level: string;
  threshold_used: number;
  recommendations: string[];
  disclaimer: string;
}

// Always a relative path. During "ng serve", proxy.conf.json forwards /api to the
// PHP API; in Docker and on AWS, nginx forwards /api to the api container.
const API_BASE = '/api';

@Injectable({ providedIn: 'root' })
export class PredictionService {
  constructor(private http: HttpClient) {}

  predict(payload: Record<string, any>): Observable<PredictionResponse> {
    return this.http.post<PredictionResponse>(`${API_BASE}/predict`, payload);
  }

  health(): Observable<any> {
    return this.http.get(`${API_BASE}/health`);
  }
}
