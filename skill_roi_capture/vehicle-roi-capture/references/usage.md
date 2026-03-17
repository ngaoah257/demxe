# Vehicle ROI Capture Usage

Tool co the xu ly 1 hoac nhieu video moi lan chay.

## Cach dung

1. Chay script. Neu khong truyen duong dan video, tool se mo hop thoai chon nhieu file video.
2. Nhan Space de play/pause video.
3. Khi tam dung, keo chuot trai de ve box quanh xe.
4. Bam phim so de gan nhan:
	- 1: car/taxi
	- 2: LGV
	- 3: HGV
	- 4: motor
	- 5: bus
5. Lap lai cho cac xe can gan nhan, bam ESC de ket thuc.

## Timestamp Extraction & Time-Slot Aggregation

Script co the tu dong extract timestamp (ngay gio) tu video neu co hien thi tren khung hinh.

Khi chay, tool se yeu cau:
1. Chon vung ROI tren khung hinh dau tien co chua thoi gian:
   - Keo chuot de chon vung ROI chua timestamp
   - Bam ENTER de xac nhan, hoac ESC de bo qua
2. Script se tu dong extract timestamp tren tung frame khi anh gan nhan
3. Ket qua se bao gom "time_slot_aggregation" - dem so phuong tien theo khung thoi gian (mac dinh 5 phut/khung)

Ket qua tong hop theo thoi gian chi co khi:
- Video co timestamp hien thi
- Script nhan dien duoc timestamp dung dinh dang (dd/mm/yyyy HH:MM:SS hoac yyyy-mm-dd HH:MM:SS)

Vi du ket qua time_slot_aggregation:
```json
{
  "08:00-08:05": {"car/taxi": 5, "LGV": 1, "HGV": 2, "motor": 0, "bus": 1},
  "08:05-08:10": {"car/taxi": 3, "LGV": 2, "HGV": 1, "motor": 1, "bus": 0}
}
```

## Chay voi VLC

Phuong an 1 khong nhung truc tiep vao giao dien VLC. VLC chi dung de mo video, con script nhan duong dan video de gan nhan thu cong.

Co 3 cach goi nhanh:

1. Copy duong dan file dang mo trong VLC roi chay:

```powershell
python scripts/traffic_counter.py "D:\video\traffic.mp4"
```

Neu muon xu ly lien tuc nhieu video:

```powershell
python scripts/traffic_counter.py "D:\video\cam1.mp4" "D:\video\cam2.mp4"
```

2. Neu lay duoc dang URI tu VLC, script cung nhan truc tiep:

```powershell
python scripts/traffic_counter.py "file:///D:/video/traffic.mp4"
```

3. Tren Windows, dung launcher co san:

```powershell
scripts\run_from_vlc.cmd "file:///D:/video/traffic.mp4"
```

4. Neu muon chay ngay tu thu muc goc cua du an:

```powershell
run_traffic_counter.bat "D:\video\traffic.mp4"
```

Mac dinh ket qua duoc luu tai `output_manual_labeling/`.
Neu chay nhieu video, moi video se co 1 thu muc con rieng va co them file tong hop `batch_summary.json` o thu muc goc output.

## Phim tat

- `Space`: play/pause video
- `+`: tang toc do tua nhanh (toi da 20x)
- `-`: giam toc do tua nhanh (toi thieu 1x)
- `B`: tua lui 1 giay
- Keo chuot trai: tao box
- `1..5`: gan nhan theo danh sach
- `C`: bo box dang cho gan nhan
- `Z`: undo box da gan nhan gan nhat (xoa crop va tru bo dem)
- `ESC`: ket thuc va luu ket qua

## Ket qua

Mac dinh ket qua nam trong `output_manual_labeling/`:

- `labels/car_taxi/`: crop da gan nhan car/taxi
- `labels/LGV/`: crop da gan nhan LGV
- `labels/HGV/`: crop da gan nhan HGV
- `labels/motor/`: crop da gan nhan motor
- `labels/bus/`: crop da gan nhan bus
- `label_counts.json`: bo dem tong so box va dem theo tung nhan (cap nhat trong luc gan nhan)
- `summary.json`: danh sach box + nhan + frame + duong dan crop

## Ghi chu

- Tool khong tu detect/track/dem nua, toan bo nhan la thao tac thu cong.
- Moi box se duoc luu ngay khi anh bam phim nhan 1..5.
- Sau khi gan nhan, box duoc giu va theo xe qua cac frame tiep theo de tranh box trung xe da gan nhan.
- Khi bam `B` de tua lui, box se hien theo dung toa do da gan nhan o frame hien tai (hien thi dang box tinh).
- Script se tu dong extract timestamp tu ROI anh voi de gan cap datetime_utc vao tung record.
- Ket qua tong hop theo khung thoi gian ap dung chi khi timestamp duoc nhan dien thanh cong.
