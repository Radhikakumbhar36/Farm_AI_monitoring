from backend.app.services.prediction_service import predict_for_snapshot

if __name__ == '__main__':
    res = predict_for_snapshot(1)
    print(res)
