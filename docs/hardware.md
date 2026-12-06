# XIAO の取り付けと給電

XIAO ESP32-S3 Sense は、StampFly の Grove コネクタから 5 V をもらって動きます。信号線はつなぎません。XIAO と StampFly の間のやりとりは無く、XIAO の映像は Wi-Fi で PC へ直接送ります。

## 用意するもの

- XIAO ESP32-S3 Sense (ピンヘッダーがはんだ付けされているもの)
- [Grove to デュポン メス ケーブル](https://docs.m5stack.com/ja/accessory/cable/Grove_to_Dupont)
- ポリイミドテープなどの絶縁テープ

## 配線

Grove to デュポン メス ケーブルのデュポン側を、XIAO ESP32-S3 Sense のピンに次のようにつなぎます。

| ケーブルの色 | つなぐ先 |
|---|---|
| 赤 | XIAO ESP32-S3 Sense の 5V |
| 黒 | XIAO ESP32-S3 Sense の GND |
| 黄 | どこにもつながない |
| 白 | どこにもつながない |

黄と白は、どこにもつないではいけません。

Grove 側は、StampFly の黒い Grove コネクタに挿します。ケーブルは絶縁テープでまとめます。

## 写真

![カメラの側から](images/hardware/xiao-on-stampfly-camera-side.png)

![斜めから](images/hardware/xiao-on-stampfly-oblique.png)

![ケーブルの側から](images/hardware/xiao-on-stampfly-cable-side.png)

## 給電についての注意

- StampFly の電池を抜くと XIAO の電源も切れます。XIAO は電源が入るたびに起動し直すので、送り先を XIAO に保存しておきます ([camera.md](camera.md))。
- XIAO の USB を PC につないだまま StampFly ごと動かすと、カメラが見つからないことがありました。カメラを使うときは、StampFly の電池か StampFly の USB-C から給電してください。
- XIAO のカメラは上下が逆さまに付く向きなので、ファームウェアで上下を反転しています (`firmware/xiao/main/main.c` の `vflip`)。

## 機体への影響

XIAO とケーブルの分だけ機体が重くなり、重心も動きます。作者の機体では、上流の設定のままだと高さが安定しなかったので、加速度計の範囲と高度の速度ループの設定を変えました ([flying.md](flying.md#xiao-を載せた機体で作者が変えた設定))。XIAO を載せた機体の質量、重心、慣性は測っていません。
