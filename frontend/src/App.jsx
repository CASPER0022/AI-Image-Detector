import { useState } from 'react'

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);

  // Handle file selection (drag & drop or click)
  const handleFileChange = (e) => {
    const selectedFile = e.target.files[0];
    if (selectedFile && selectedFile.type.startsWith('image/')) {
      setFile(selectedFile);
      // Create a URL so we can show a preview of the image
      setPreview(URL.createObjectURL(selectedFile));
      setResult(null); // Clear previous results
    }
  };

  // Send the image to our FastAPI backend
  const handleAnalyze = async () => {
    if (!file) return;

    setLoading(true);
    // We use FormData because we are sending a physical file, not just text (JSON)
    const formData = new FormData();
    formData.append("file", file);

    try {
      // Send POST request to our FastAPI server
      const response = await fetch("http://localhost:8000/api/analyze", {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        throw new Error("Network response was not ok");
      }

      const data = await response.json();
      setResult(data);
    } catch (error) {
      console.error("Error analyzing image:", error);
      alert("Failed to analyze image. Make sure the FastAPI backend is running!");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-gradient-premium flex flex-col items-center py-12 px-4">
      {/* Header */}
      <div className="text-center mb-10">
        <h1 className="text-4xl md:text-5xl font-extrabold text-transparent bg-clip-text bg-gradient-to-r from-blue-400 to-purple-500 tracking-tight">
          AI Image Authenticity Detector
        </h1>
        <p className="mt-3 text-gray-400 max-w-xl mx-auto">
          Upload an image to analyze its gradient field variance. Built with FastAPI, React, and Math.
        </p>
      </div>

      {/* Main Glass Panel */}
      <div className="glass-panel rounded-2xl w-full max-w-3xl p-8 flex flex-col items-center shadow-2xl">
        
        {/* Upload Area */}
        <div className="w-full">
          <label 
            htmlFor="file-upload" 
            className="flex flex-col items-center justify-center w-full h-64 border-2 border-dashed border-gray-600 rounded-xl cursor-pointer hover:border-blue-500 hover:bg-white/5 transition-all duration-300 relative overflow-hidden"
          >
            {preview ? (
              <img src={preview} alt="Preview" className="absolute inset-0 w-full h-full object-contain opacity-80" />
            ) : (
              <div className="flex flex-col items-center justify-center pt-5 pb-6">
                <svg className="w-10 h-10 mb-3 text-gray-400" fill="none" stroke="currentColor" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12"></path></svg>
                <p className="mb-2 text-sm text-gray-400"><span className="font-semibold text-blue-400">Click to upload</span> or drag and drop</p>
                <p className="text-xs text-gray-500">PNG, JPG, or JPEG</p>
              </div>
            )}
            <input id="file-upload" type="file" className="hidden" accept="image/*" onChange={handleFileChange} />
          </label>
        </div>

        {/* Analyze Button */}
        {file && !result && (
          <button 
            onClick={handleAnalyze}
            disabled={loading}
            className={`mt-6 w-full py-3 px-4 rounded-xl font-bold text-white shadow-lg transition-all ${loading ? 'bg-gray-600 cursor-not-allowed' : 'bg-gradient-to-r from-blue-600 to-purple-600 hover:scale-[1.02]'}`}
          >
            {loading ? 'Analyzing Gradient Fields...' : 'Detect AI'}
          </button>
        )}

        {/* Results Area */}
        {result && (
          <div className="mt-8 w-full p-6 rounded-xl bg-black/40 border border-gray-700 animate-fade-in">
            <h3 className="text-xl font-bold text-gray-200 mb-4 border-b border-gray-700 pb-2">Analysis Results</h3>
            
            <div className="flex flex-col md:flex-row justify-between items-center gap-6">
              {/* Prediction Badge */}
              <div className={`flex flex-col items-center justify-center p-6 rounded-xl w-full md:w-1/2 border ${result.prediction === 'AI GENERATED' ? 'bg-red-500/10 border-red-500/50' : 'bg-green-500/10 border-green-500/50'}`}>
                <span className="text-sm text-gray-400 uppercase tracking-widest mb-1">Prediction</span>
                <span className={`text-2xl font-black ${result.prediction === 'AI GENERATED' ? 'text-red-400' : 'text-green-400'}`}>
                  {result.prediction}
                </span>
                <span className="mt-2 text-sm text-gray-300">Confidence: <b className="text-white">{result.confidence}%</b></span>
              </div>

              {/* Math Stats */}
              <div className="w-full md:w-1/2 space-y-3">
                <div className="flex justify-between items-center p-3 rounded bg-white/5">
                  <span className="text-gray-400">Variance Ratio</span>
                  <span className="font-mono text-blue-400">{result.variance_ratio}</span>
                </div>
                <div className="flex justify-between items-center p-3 rounded bg-white/5">
                  <span className="text-gray-400">Math Threshold</span>
                  <span className="font-mono text-purple-400">{result.threshold_used}</span>
                </div>
                <p className="text-xs text-gray-500 mt-2">
                  * Real photos typically have a variance ratio {'>'} {result.threshold_used} due to natural light physics.
                </p>
              </div>
            </div>
          </div>
        )}

      </div>
    </div>
  )
}

export default App
