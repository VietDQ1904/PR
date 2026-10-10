import { useEffect, useRef, useState } from 'react'
import './App.css'

interface Prediction {
  class: string
  class_id: number
  confidence: number
}

const API_URL = 'http://127.0.0.1:8000'
const INFERENCE_INTERVAL = 1500

function App() {
  const videoRef = useRef<HTMLVideoElement | null>(null)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const isPredictingRef = useRef(false)

  const [cameraOn, setCameraOn] = useState(false)
  const [prediction, setPrediction] =
    useState<Prediction | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const startCamera = async () => {
    try {
      setError('')

      const stream =
        await navigator.mediaDevices.getUserMedia({
          video: {
            width: { ideal: 1280 },
            height: { ideal: 720 },
          },
          audio: false,
        })

      streamRef.current = stream

      if (videoRef.current) {
        videoRef.current.srcObject = stream
      }

      setCameraOn(true)

    } catch (err) {
      console.error(err)

      setError(
        'Không thể truy cập webcam. ' +
        'Hãy kiểm tra quyền camera của trình duyệt.'
      )
    }
  }

  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current
        .getTracks()
        .forEach((track) => track.stop())

      streamRef.current = null
    }

    if (videoRef.current) {
      videoRef.current.srcObject = null
    }

    setCameraOn(false)
    setPrediction(null)
  }

  const predictFrame = async () => {
    if (isPredictingRef.current) {
      return
    }

    const video = videoRef.current
    const canvas = canvasRef.current

    if (
      !video ||
      !canvas ||
      !cameraOn ||
      video.readyState < 2 ||
      video.videoWidth === 0 ||
      video.videoHeight === 0
    ) {
      return
    }

    isPredictingRef.current = true
    setLoading(true)
    setError('')

    try {
      canvas.width = video.videoWidth
      canvas.height = video.videoHeight

      const context = canvas.getContext('2d')

      if (!context) {
        return
      }

      // Lấy frame hiện tại từ webcam
      context.drawImage(
        video,
        0,
        0,
        canvas.width,
        canvas.height
      )

      // Chuyển frame thành JPEG
      const blob = await new Promise<Blob | null>(
        (resolve) => {
          canvas.toBlob(
            resolve,
            'image/jpeg',
            0.85
          )
        }
      )

      if (!blob) {
        return
      }

      // Tạo multipart/form-data
      const formData = new FormData()

      formData.append(
        'file',
        blob,
        'frame.jpg'
      )

      // Gửi tới FastAPI
      const response = await fetch(
        `${API_URL}/predict`,
        {
          method: 'POST',
          body: formData,
        }
      )

      if (!response.ok) {
        throw new Error(
          `FastAPI returned ${response.status}`
        )
      }

      const result: Prediction =
        await response.json()

      setPrediction(result)

    } catch (err) {
      console.error(err)

      setError(
        'Không thể kết nối tới FastAPI.'
      )

    } finally {
      isPredictingRef.current = false
      setLoading(false)
    }
  }

  // Chạy inference mỗi 3 giây
  useEffect(() => {
    if (!cameraOn) {
      return
    }

    const intervalId = window.setInterval(
      predictFrame,
      INFERENCE_INTERVAL
    )

    return () => {
      window.clearInterval(intervalId)
    }
  }, [cameraOn])

  // Cleanup webcam
  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current
          .getTracks()
          .forEach((track) => track.stop())
      }
    }
  }, [])

  return (
    <main className="app">
      <div className="container">

        <h1>
          Garbage Classification
        </h1>

        <p className="subtitle">
          Phân loại rác bằng AI
        </p>

        <div className="camera-wrapper">

          <video
            ref={videoRef}
            autoPlay
            playsInline
            muted
            className="camera"
          />

          {!cameraOn && (
            <div className="camera-placeholder">
              Camera chưa được bật
            </div>
          )}

        </div>

        <canvas
          ref={canvasRef}
          hidden
        />

        <div className="controls">

          {!cameraOn ? (
            <button
              className="button"
              onClick={startCamera}
            >
              Bật camera
            </button>
          ) : (
            <button
              className="button stop"
              onClick={stopCamera}
            >
              Tắt camera
            </button>
          )}

        </div>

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

        {prediction && (
          <section className="result">

            <h2>
              Kết quả nhận diện
            </h2>

            <div className="class-name">
              {prediction.class}
            </div>

            <div className="confidence">
              Confidence:{' '}
              {(prediction.confidence * 100).toFixed(2)}%
            </div>

          </section>
        )}

        <p className="interval">
          AI phân loại rác
        </p>

      </div>
    </main>
  )
}

export default App

