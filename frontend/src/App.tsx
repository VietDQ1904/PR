
import { useEffect, useRef, useState } from 'react'
import './App.css'

interface BoundingBox {
  x1: number
  y1: number
  x2: number
  y2: number
}

interface Detection {
  class_id: number
  class_name: string
  confidence: number
  bbox: BoundingBox
}

interface Prediction {
  class: string
  class_id: number
  confidence: number
  inference_time: number
  classification_time: number
  detection_time: number
  probabilities: Record<string, number>
  detections: Detection[]
}

const API_URL = 'http://127.0.0.1:8000'
const DETECTION_CONFIDENCE = 0.25

function App() {
  const videoRef = useRef<HTMLVideoElement | null>(null)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const imageRef = useRef<HTMLImageElement | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const fileInputRef = useRef<HTMLInputElement | null>(null)

  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState('')
  const [cameraOn, setCameraOn] = useState(false)
  const [prediction, setPrediction] = useState<Prediction | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  // STOP CAMERA
  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop())
      streamRef.current = null
    }

    if (videoRef.current) {
      videoRef.current.pause()
      videoRef.current.srcObject = null
    }

    setCameraReady(false)
    setCameraOn(false)
  }

  // CLEANUP
  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach(track => track.stop())
      }
    }
  }, [])

  // SET SELECTED IMAGE
  const selectImage = (file: File) => {
    if (!file.type.startsWith('image/')) {
      setError('Vui lòng chọn một file hình ảnh hợp lệ.')
      return
    }

    stopCamera()

    setError('')
    setPrediction(null)
    setSelectedFile(file)

    setPreviewUrl(previousUrl => {
      if (previousUrl) URL.revokeObjectURL(previousUrl)
      return URL.createObjectURL(file)
    })
  }

  // UPLOAD IMAGE
  const handleFileChange = (
    event: React.ChangeEvent<HTMLInputElement>
  ) => {
    const file = event.target.files?.[0]

    if (file) {
      selectImage(file)
    }

    // Allow selecting the same image again
    event.target.value = ''
  }

  const [cameraReady, setCameraReady] = useState(false)

  // START CAMERA
const startCamera = async () => {
  try {
    setError('')
    setPrediction(null)
    setCameraReady(false)

    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: { ideal: 'environment' },
        width: { ideal: 1280 },
        height: { ideal: 720 }
      },
      audio: false
    })

    streamRef.current = stream

    // Mount video element first
    setCameraOn(true)

  } catch (err) {
    console.error('Camera error:', err)

    setError(
      'Không thể truy cập camera. Hãy kiểm tra quyền camera của trình duyệt.'
    )
  }
}

// ATTACH STREAM AFTER VIDEO ELEMENT IS MOUNTED
useEffect(() => {
  if (!cameraOn) return

  const video = videoRef.current
  const stream = streamRef.current

  if (!video || !stream) return

  video.srcObject = stream

  const handleVideoReady = async () => {
    try {
      await video.play()

      if (video.videoWidth > 0 && video.videoHeight > 0) {
        setCameraReady(true)
        setError('')
      }
    } catch (err) {
      console.error('Video playback error:', err)
      setError('Không thể phát hình ảnh từ camera.')
    }
  }

  const handleLoadedData = () => {
      if (video.videoWidth > 0 && video.videoHeight > 0) {
        setCameraReady(true)
        setError('')
      }
    }

    video.addEventListener('loadedmetadata', handleVideoReady)
    video.addEventListener('loadeddata', handleLoadedData)

    if (video.readyState >= 2) {
      handleVideoReady()
    }

    return () => {
      video.removeEventListener('loadedmetadata', handleVideoReady)
      video.removeEventListener('loadeddata', handleLoadedData)
    }
  }, [cameraOn])

  // CAPTURE ONE PHOTO
  const capturePhoto = () => {
    const video = videoRef.current

    if (!video || !video.videoWidth || !video.videoHeight) {
      setError('Camera chưa sẵn sàng.')
      return
    }

    const canvas = document.createElement('canvas')

    canvas.width = video.videoWidth
    canvas.height = video.videoHeight

    const context = canvas.getContext('2d')

    if (!context) {
      setError('Không thể chụp ảnh.')
      return
    }

    context.drawImage(
      video,
      0,
      0,
      canvas.width,
      canvas.height
    )

    canvas.toBlob(
      blob => {
        if (!blob) {
          setError('Không thể tạo ảnh.')
          return
        }

        const file = new File(
          [blob],
          `garbage_${Date.now()}.jpg`,
          { type: 'image/jpeg' }
        )

        selectImage(file)
      },
      'image/jpeg',
      0.95
    )

    stopCamera()
  }

  // PREDICT IMAGE
  const predictImage = async () => {
    if (!selectedFile) {
      setError('Vui lòng chọn hoặc chụp một ảnh trước.')
      return
    }

    try {
      setLoading(true)
      setError('')
      setPrediction(null)

      const formData = new FormData()

      formData.append('file', selectedFile)

      const response = await fetch(`${API_URL}/predict`, {
        method: 'POST',
        body: formData
      })

      if (!response.ok) {
        const message = await response.text()
        throw new Error(message)
      }

      const result: Prediction = await response.json()

      setPrediction(result)

    } catch (err) {
      console.error(err)
      setError(
        'Không thể phân tích ảnh. Hãy kiểm tra kết nối FastAPI.'
      )
    } finally {
      setLoading(false)
    }
  }

  // DRAW BOUNDING BOXES
  const drawBoundingBoxes = () => {
    const image = imageRef.current
    const canvas = canvasRef.current

    if (!image || !canvas || !prediction) return

    const width = image.naturalWidth
    const height = image.naturalHeight

    if (!width || !height) return

    canvas.width = width
    canvas.height = height

    const context = canvas.getContext('2d')

    if (!context) return

    context.clearRect(0, 0, width, height)

    prediction.detections.forEach(detection => {
      const { x1, y1, x2, y2 } = detection.bbox

      const boxWidth = x2 - x1
      const boxHeight = y2 - y1

      context.strokeStyle = '#00ff00'
      context.lineWidth = Math.max(2, width / 300)

      context.strokeRect(
        x1,
        y1,
        boxWidth,
        boxHeight
      )

      // Use ResNet50 prediction
      const label =
        `${detection.class_name} ` +
        `${(detection.confidence * 100).toFixed(1)}%`

      const fontSize = Math.max(14, width / 50)

      context.font = `bold ${fontSize}px Arial`

      const textWidth = context.measureText(label).width
      const labelHeight = fontSize + 10

      const labelY = Math.max(0, y1 - labelHeight)

      context.fillStyle = '#00ff00'

      context.fillRect(
        x1,
        labelY,
        textWidth + 12,
        labelHeight
      )

      context.fillStyle = '#000000'

      context.fillText(
        label,
        x1 + 6,
        labelY + fontSize
      )
    })
  }

  useEffect(() => {
    if (prediction && previewUrl) {
      drawBoundingBoxes()
    }
  }, [prediction, previewUrl])

  // DOWNLOAD RESULT IMAGE
  const saveImage = () => {
    const image = imageRef.current

    if (!image) return

    const canvas = document.createElement('canvas')

    canvas.width = image.naturalWidth
    canvas.height = image.naturalHeight

    const context = canvas.getContext('2d')

    if (!context) return

    context.drawImage(image, 0, 0)

    
    if (prediction) {
      prediction.detections.forEach(detection => {
        const { x1, y1, x2, y2 } = detection.bbox

        context.strokeStyle = '#00ff00'
        context.lineWidth = Math.max(2, canvas.width / 300)

        context.strokeRect(
          x1,
          y1,
          x2 - x1,
          y2 - y1
        )

        // ResNet50 prediction
        const label =
          `${detection.class_name} ` +
          `${(detection.confidence * 100).toFixed(1)}%`

        const fontSize = Math.max(14, canvas.width / 50)

        context.font = `bold ${fontSize}px Arial`

        const textWidth = context.measureText(label).width
        const labelY = Math.max(0, y1 - fontSize - 10)

        context.fillStyle = '#00ff00'

        context.fillRect(
          x1,
          labelY,
          textWidth + 12,
          fontSize + 10
        )

        context.fillStyle = '#000000'

        context.fillText(
          label,
          x1 + 6,
          labelY + fontSize
        )
      })
    }

    canvas.toBlob(blob => {
      if (!blob) return

      const url = URL.createObjectURL(blob)
      const link = document.createElement('a')

      link.href = url
      link.download = `garbage_result_${Date.now()}.jpg`

      link.click()

      URL.revokeObjectURL(url)
    }, 'image/jpeg', 0.95)
  }

  // RESET
  const resetImage = () => {
    setSelectedFile(null)
    setPrediction(null)
    setError('')

    setPreviewUrl(previousUrl => {
      if (previousUrl) URL.revokeObjectURL(previousUrl)
      return ''
    })

    stopCamera()
  }

  const sortedProbabilities = prediction
    ? Object.entries(prediction.probabilities).sort(
        ([, a], [, b]) => b - a
      )
    : []

  return (
    <main className="app">
      <div className="container">

        <h1>Garbage Classification</h1>

        <p className="subtitle">
          Phân loại và nhận diện rác bằng AI
        </p>

        {/* INPUT OPTIONS */}
        <div className="controls">

          <input
            ref={fileInputRef}
            type="file"
            accept="image/jpeg,image/png,image/webp"
            hidden
            onChange={handleFileChange}
          />

          <button
            className="button"
            onClick={() => fileInputRef.current?.click()}
            disabled={loading}
          >
            Tải ảnh lên
          </button>

          {!cameraOn ? (
            <button
              className="button"
              onClick={startCamera}
              disabled={loading}
            >
              Chụp ảnh
            </button>
          ) : (
            <button
              className="button"
              onClick={stopCamera}
            >
              Tắt camera
            </button>
          )}

        </div>

        {/* CAMERA PREVIEW */}
        {cameraOn && (
          <div className="camera-wrapper">
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              className="camera"
            />

            <button
              className="button capture-button"
              onClick={capturePhoto}
              disabled={!cameraReady}
            >
              {cameraReady ? 'Chụp một ảnh' : 'Đang khởi tạo camera...'}
            </button>
          </div>
        )}

        {/* IMAGE PREVIEW */}
        {previewUrl && !cameraOn && (
          <section className="image-section">

            <h2>Ảnh đầu vào</h2>

            <div className="image-wrapper">
              <img
                ref={imageRef}
                src={previewUrl}
                alt="Selected garbage"
                className="preview-image"
                onLoad={drawBoundingBoxes}
              />

              {prediction && (
                <canvas
                  ref={canvasRef}
                  className="bounding-box-overlay"
                />
              )}
            </div>

            <div className="controls">

              <button
                className="button"
                onClick={predictImage}
                disabled={loading}
              >
                {loading ? 'Đang phân tích...' : 'Phân tích ảnh'}
              </button>

              <button
                className="button stop"
                onClick={resetImage}
                disabled={loading}
              >
                Xóa ảnh
              </button>

              {prediction && (
                <button
                  className="button save"
                  onClick={saveImage}
                >
                  Lưu kết quả
                </button>
              )}

            </div>

          </section>
        )}

        {/* STATUS */}
        {loading && (
          <p className="status">
            Đang phân tích hình ảnh...
          </p>
        )}

        {error && (
          <p className="error">
            {error}
          </p>
        )}

        {/* RESULTS */}
        {prediction && (
          <section className="result">

            <h2>Kết quả nhận diện</h2>

            <div className="class-name">
              {prediction.class}
            </div>

            <div className="confidence">
              Độ tin cậy:
              {' '}
              {(prediction.confidence * 100).toFixed(2)}%
            </div>

            <div className="inference_time">
              Tổng thời gian inference:
              {' '}
              {prediction.inference_time.toFixed(2)} ms
            </div>

            <div className="inference_time">
              Classification:
              {' '}
              {prediction.classification_time.toFixed(2)} ms
            </div>

            <div className="inference_time">
              Detection:
              {' '}
              {prediction.detection_time.toFixed(2)} ms
            </div>

            {/* DETECTIONS */}
            <div className="detections">
              {prediction.detections.map((detection, index) => (
                <div
                  className="detection-row"
                  key={`${detection.class_id}-${index}`}
                >
                  <span>{detection.class_name}</span>

                  <span>
                    {(detection.confidence * 100).toFixed(2)}%
                  </span>
                </div>
              ))}
            </div>

            {/* CLASS PROBABILITIES */}
            <div className="probabilities">

              <h3>Xác suất các lớp</h3>

              {sortedProbabilities.map(
                ([className, probability]) => (
                  <div
                    className="probability-row"
                    key={className}
                  >
                    <span>{className + ": "}</span>
                    <span>
                      {(probability * 100).toFixed(2)}%
                    </span>
                  </div>
                )
              )}

            </div>

          </section>
        )}

        <p className="interval">
          AI phân loại và nhận diện rác
        </p>

      </div>
    </main>
  )
}

export default App
