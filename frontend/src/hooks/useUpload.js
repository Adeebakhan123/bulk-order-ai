/**
 * useUpload.js
 * 
 * Custom hook for uploading PDFs to /api/upload with:
 *  - Axios multipart upload + progress tracking
 *  - Job status polling every 2s until done/failed
 *  - Full error handling
 */

import { useState, useRef, useCallback } from 'react';
import axios from 'axios';

// In dev, Vite proxies /api → http://127.0.0.1:8000 (vite.config.js)
// In production set VITE_API_BASE_URL to your backend URL
const API_BASE = import.meta.env.VITE_API_BASE_URL ?? '';

/**
 * @typedef {Object} UploadState
 * @property {number} uploadProgress  - 0-100 during HTTP upload phase
 * @property {string|null} jobId      - The job ID returned after upload
 * @property {'idle'|'uploading'|'processing'|'done'|'error'} status
 * @property {number} totalFiles
 * @property {number} processedFiles
 * @property {number} failedFiles
 * @property {string[]} errors
 * @property {string|null} error      - Upload-level error message
 */

export function useUpload() {
  const [uploadProgress, setUploadProgress] = useState(0);
  const [jobId, setJobId] = useState(null);
  const [status, setStatus] = useState('idle'); // 'idle'|'uploading'|'processing'|'done'|'error'
  const [totalFiles, setTotalFiles] = useState(0);
  const [processedFiles, setProcessedFiles] = useState(0);
  const [failedFiles, setFailedFiles] = useState(0);
  const [errors, setErrors] = useState([]);
  const [error, setError] = useState(null);

  const pollRef = useRef(null);

  /** Stop any active polling interval */
  const stopPolling = useCallback(() => {
    if (pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
  }, []);

  /** Poll /api/status/{jobId} every 2s until terminal state */
  const startPolling = useCallback((id) => {
    stopPolling();
    pollRef.current = setInterval(async () => {
      try {
        const res = await axios.get(`${API_BASE}/api/status/${id}`);
        const data = res.data;

        setProcessedFiles(data.processed ?? 0);
        setFailedFiles(data.failed ?? 0);
        setErrors(data.errors ?? []);

        if (data.status === 'done') {
          setStatus('done');
          stopPolling();
        } else if (data.status === 'failed') {
          setStatus('error');
          setError('Ingestion pipeline failed. Check error list.');
          stopPolling();
        }
        // else 'processing' — keep polling
      } catch (err) {
        console.error('[useUpload] polling error:', err);
        // Don't stop polling on transient network errors
      }
    }, 2000);
  }, [stopPolling]);

  /**
   * Upload an array of File objects.
   * @param {File[]} files
   */
  const upload = useCallback(async (files) => {
    if (!files || files.length === 0) return;

    // Reset state
    stopPolling();
    setStatus('uploading');
    setUploadProgress(0);
    setJobId(null);
    setTotalFiles(files.length);
    setProcessedFiles(0);
    setFailedFiles(0);
    setErrors([]);
    setError(null);

    const formData = new FormData();
    files.forEach((file) => formData.append('files', file));

    try {
      const res = await axios.post(`${API_BASE}/api/upload`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
        onUploadProgress: (event) => {
          if (event.total) {
            const pct = Math.round((event.loaded * 100) / event.total);
            setUploadProgress(pct);
          }
        },
      });

      const { job_id, file_count } = res.data;
      setJobId(job_id);
      setTotalFiles(file_count ?? files.length);
      setStatus('processing');
      startPolling(job_id);
    } catch (err) {
      console.error('[useUpload] upload error:', err);
      const msg =
        err.response?.data?.detail ||
        err.message ||
        'Upload failed. Please try again.';
      setError(msg);
      setStatus('error');
    }
  }, [startPolling, stopPolling]);

  /** Allow user to reset back to idle */
  const reset = useCallback(() => {
    stopPolling();
    setUploadProgress(0);
    setJobId(null);
    setStatus('idle');
    setTotalFiles(0);
    setProcessedFiles(0);
    setFailedFiles(0);
    setErrors([]);
    setError(null);
  }, [stopPolling]);

  return {
    upload,
    reset,
    uploadProgress,
    jobId,
    status,
    totalFiles,
    processedFiles,
    failedFiles,
    errors,
    error,
  };
}
