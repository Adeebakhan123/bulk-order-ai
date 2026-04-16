/**
 * UploadPanel.jsx
 *
 * Drag-and-drop PDF uploader with:
 *  - react-dropzone (.pdf only)
 *  - Scrollable file list (max 10 visible)
 *  - Upload progress bar (axios onUploadProgress)
 *  - Job status polling (via useUpload hook)
 *  - Per-file processing counter
 *  - Green "Ready to query" and red error states
 *  - DELETE /api/documents support (individual file removal pre-upload)
 */

import React, { useState } from 'react';
import { useDropzone } from 'react-dropzone';
import {
  UploadCloud,
  FileText,
  X,
  CheckCircle2,
  AlertCircle,
  Loader2,
  Trash2,
  RefreshCw,
} from 'lucide-react';
import { useUpload } from '../hooks/useUpload';
import { StatusBadge } from './StatusBadge';

function formatBytes(bytes) {
  if (bytes === 0) return '0 B';
  const k = 1024;
  const sizes = ['B', 'KB', 'MB', 'GB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return `${parseFloat((bytes / Math.pow(k, i)).toFixed(1))} ${sizes[i]}`;
}

export function UploadPanel() {
  const [selectedFiles, setSelectedFiles] = useState([]);

  const {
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
  } = useUpload();

  /* ── Dropzone ── */
  const { getRootProps, getInputProps, isDragActive, isDragReject } =
    useDropzone({
      accept: { 'application/pdf': ['.pdf'] },
      multiple: true,
      disabled: status === 'uploading' || status === 'processing',
      onDrop: (accepted, rejected) => {
        if (rejected.length > 0) return; // react-dropzone shows its own feedback
        setSelectedFiles((prev) => {
          // Deduplicate by name
          const existing = new Set(prev.map((f) => f.name));
          const newFiles = accepted.filter((f) => !existing.has(f.name));
          return [...prev, ...newFiles];
        });
      },
    });

  const removeFile = (name) =>
    setSelectedFiles((prev) => prev.filter((f) => f.name !== name));

  const handleUpload = () => {
    if (selectedFiles.length === 0) return;
    upload(selectedFiles);
  };

  const handleReset = () => {
    reset();
    setSelectedFiles([]);
  };

  const isIdle = status === 'idle';
  const isBusy = status === 'uploading' || status === 'processing';
  const isDone = status === 'done';
  const isError = status === 'error';

  /* Processing progress percentage */
  const processingPct =
    totalFiles > 0 ? Math.round((processedFiles / totalFiles) * 100) : 0;

  return (
    <div className="glass-card p-5 flex flex-col gap-4 h-full">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-sm font-semibold text-gray-100">
            Document Upload
          </h2>
          <p className="text-xs text-gray-500 mt-0.5">
            Drop order PDFs to index them
          </p>
        </div>
        <StatusBadge status={status} />
      </div>

      {/* Drop zone */}
      {!isBusy && !isDone && (
        <div
          {...getRootProps()}
          className={`
            relative rounded-xl border-2 border-dashed cursor-pointer
            transition-all duration-200 p-6 text-center
            flex flex-col items-center justify-center gap-2
            ${
              isDragActive && !isDragReject
                ? 'border-violet-500 bg-violet-500/10 scale-[1.02]'
                : isDragReject
                ? 'border-red-500 bg-red-500/10'
                : 'border-white/10 hover:border-violet-500/50 hover:bg-white/[0.03]'
            }
          `}
        >
          <input {...getInputProps()} id="pdf-dropzone-input" />
          <div
            className={`
            w-12 h-12 rounded-xl flex items-center justify-center mb-1
            ${isDragActive && !isDragReject ? 'bg-violet-500/20' : 'bg-white/5'}
          `}
          >
            <UploadCloud
              size={24}
              className={
                isDragActive && !isDragReject
                  ? 'text-violet-400'
                  : 'text-gray-500'
              }
            />
          </div>
          <p className="text-sm font-medium text-gray-300">
            {isDragActive && !isDragReject
              ? 'Release to add files'
              : isDragReject
              ? 'Only PDF files accepted'
              : 'Drag & drop PDFs here'}
          </p>
          <p className="text-xs text-gray-600">or click to browse</p>
        </div>
      )}

      {/* Selected file list */}
      {selectedFiles.length > 0 && !isBusy && !isDone && (
        <div className="flex flex-col gap-2">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-gray-400">
              {selectedFiles.length} file{selectedFiles.length !== 1 ? 's' : ''} selected
            </span>
            <button
              onClick={() => setSelectedFiles([])}
              className="text-xs text-gray-600 hover:text-red-400 transition-colors"
            >
              Clear all
            </button>
          </div>

          {/* Scrollable list */}
          <ul className="space-y-1 max-h-48 overflow-y-auto pr-1">
            {selectedFiles.map((file) => (
              <li
                key={file.name}
                className="flex items-center gap-2 bg-white/[0.04] rounded-lg px-3 py-2 animate-scale-in"
              >
                <FileText size={13} className="text-violet-400 shrink-0" />
                <span className="flex-1 text-xs text-gray-300 truncate">
                  {file.name}
                </span>
                <span className="text-xs text-gray-600 shrink-0">
                  {formatBytes(file.size)}
                </span>
                <button
                  onClick={() => removeFile(file.name)}
                  className="shrink-0 text-gray-600 hover:text-red-400 transition-colors ml-1"
                  aria-label={`Remove ${file.name}`}
                >
                  <X size={13} />
                </button>
              </li>
            ))}
          </ul>

          {/* Upload button */}
          <button
            id="upload-submit-btn"
            onClick={handleUpload}
            className="
              mt-1 w-full py-2.5 rounded-xl text-sm font-semibold
              bg-gradient-to-r from-violet-600 to-purple-700
              hover:from-violet-500 hover:to-purple-600
              text-white transition-all duration-200
              shadow-lg shadow-violet-900/30 glow-accent-hover
              flex items-center justify-center gap-2
            "
          >
            <UploadCloud size={15} />
            Upload {selectedFiles.length} PDF{selectedFiles.length !== 1 ? 's' : ''}
          </button>
        </div>
      )}

      {/* ── Upload progress ── */}
      {status === 'uploading' && (
        <div className="flex flex-col gap-2 animate-fade-up">
          <div className="flex items-center justify-between text-xs text-gray-400">
            <span className="flex items-center gap-1.5">
              <Loader2 size={12} className="animate-spin text-sky-400" />
              Uploading files…
            </span>
            <span className="font-mono text-sky-400">{uploadProgress}%</span>
          </div>
          <div className="h-1.5 w-full rounded-full bg-white/5 overflow-hidden">
            <div
              className="h-full rounded-full bg-gradient-to-r from-sky-500 to-violet-500 transition-all duration-300"
              style={{ width: `${uploadProgress}%` }}
            />
          </div>
        </div>
      )}

      {/* ── Processing progress ── */}
      {status === 'processing' && (
        <div className="flex flex-col gap-3 animate-fade-up">
          <div className="flex items-center gap-2">
            <Loader2 size={14} className="animate-spin text-amber-400 shrink-0" />
            <div className="flex-1">
              <div className="flex justify-between text-xs text-gray-400 mb-1.5">
                <span>Indexing documents…</span>
                <span className="font-mono text-amber-400">
                  {processedFiles} / {totalFiles}
                </span>
              </div>
              <div className="h-1.5 w-full rounded-full bg-white/5 overflow-hidden">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-amber-500 to-orange-500 transition-all duration-500"
                  style={{
                    width: `${processingPct}%`,
                    animation: 'progressPulse 2s ease-in-out infinite',
                  }}
                />
              </div>
            </div>
          </div>

          {jobId && (
            <p className="text-xs text-gray-600 font-mono truncate">
              Job: {jobId}
            </p>
          )}
        </div>
      )}

      {/* ── Done state ── */}
      {isDone && (
        <div className="flex flex-col gap-3 animate-fade-up">
          <div className="flex items-center gap-3 bg-emerald-500/10 border border-emerald-500/20 rounded-xl p-3">
            <CheckCircle2 size={20} className="text-emerald-400 shrink-0" />
            <div className="flex-1">
              <p className="text-sm font-semibold text-emerald-300">
                Ready to query
              </p>
              <p className="text-xs text-gray-500 mt-0.5">
                {processedFiles} document{processedFiles !== 1 ? 's' : ''} indexed
                {failedFiles > 0 && (
                  <span className="text-red-400 ml-1">
                    · {failedFiles} failed
                  </span>
                )}
              </p>
            </div>
          </div>

          {/* Failed file errors */}
          {errors.length > 0 && (
            <div className="max-h-28 overflow-y-auto space-y-1">
              {errors.map((err, i) => (
                <div
                  key={i}
                  className="flex items-start gap-2 bg-red-500/10 border border-red-500/15 rounded-lg px-3 py-2 text-xs text-red-300"
                >
                  <AlertCircle size={11} className="shrink-0 mt-0.5" />
                  <span className="break-all">{err}</span>
                </div>
              ))}
            </div>
          )}

          <button
            onClick={handleReset}
            className="flex items-center justify-center gap-1.5 text-xs text-gray-500 hover:text-gray-300 transition-colors"
          >
            <RefreshCw size={12} />
            Upload more files
          </button>
        </div>
      )}

      {/* ── Error state ── */}
      {isError && (
        <div className="flex flex-col gap-3 animate-fade-up">
          <div className="flex items-start gap-3 bg-red-500/10 border border-red-500/20 rounded-xl p-3">
            <AlertCircle size={18} className="text-red-400 shrink-0 mt-0.5" />
            <div>
              <p className="text-sm font-semibold text-red-300">Upload failed</p>
              {error && (
                <p className="text-xs text-gray-400 mt-1 break-all">{error}</p>
              )}
            </div>
          </div>

          {errors.length > 0 && (
            <div className="max-h-28 overflow-y-auto space-y-1">
              {errors.map((err, i) => (
                <div
                  key={i}
                  className="text-xs text-red-300 bg-red-500/10 border border-red-500/10 rounded-lg px-3 py-2 break-all"
                >
                  {err}
                </div>
              ))}
            </div>
          )}

          <button
            onClick={handleReset}
            className="
              w-full py-2 rounded-xl text-sm font-medium
              border border-white/10 text-gray-400
              hover:bg-white/5 hover:text-gray-200
              transition-all flex items-center justify-center gap-2
            "
          >
            <RefreshCw size={13} />
            Try again
          </button>
        </div>
      )}

      {/* Empty idle state hint */}
      {isIdle && selectedFiles.length === 0 && (
        <p className="text-center text-xs text-gray-600 mt-auto">
          Supports up to 1,000 PDFs per batch
        </p>
      )}
    </div>
  );
}
