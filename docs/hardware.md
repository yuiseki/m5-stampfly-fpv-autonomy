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
- 電池をつないだ瞬間に、XIAO のカメラの電源が立たない回があります。作者の機体では 2026-12-06 に、電池での起動 4 回のうち 3 回で起きました (電池 4.1〜4.3 V)。XIAO 本体と Wi-Fi は動き、カメラの制御線 (SCCB) が 2 本とも低い電圧のままになります。XIAO ESP32-S3 Sense にはカメラのリセット線が無いので、ファームウェアの再試行でも再起動でも戻りません。電池を挿し直すと立ちました。XIAO の USB から給電した起動では起きていません。原因 (Grove から来る電圧の立ち上がり方など) は測っていません。
- この状態は `xc.py <XIAO の IP> diag` が `stage=sccb_bus sda=0 scl=0` と返し、`record.py` も映像が来ない理由として表示します ([camera.md](camera.md#カメラの状態を-xiao-に聞く))。飛ばす前に `record.py` で映像が来ていることを確かめてください。
- 電池が減ると、XIAO は飛行中に電源電圧の低下 (ブラウンアウト) で再起動します。作者の機体では、置いた状態で 4.09 V の電池は飛行中も 3.71 V 以上を保ち、XIAO は再起動しませんでした。3.84〜3.98 V から飛ばした 3 回は飛行中に 3.50〜3.57 V まで下がり、3 回とも離陸か着陸の瞬間に XIAO が再起動しました (XIAO の報告するリセット理由 9)。最後の回は機体も 0.26 m まで沈みました。離陸する道具は、置いた状態で 4.0 V 未満なら離陸を断ります (`--min-start-bat`)。
- XIAO が再起動しても、設定は保存してあるので 5 秒ほどで映像は戻ります。`record.py` は再起動を検出して表示します。
- XIAO のカメラは上下が逆さまに付く向きなので、ファームウェアで上下を反転しています (`firmware/xiao/main/main.c` の `vflip`)。

## 機体への影響

XIAO とケーブルの分だけ機体が重くなり、重心も動きます。作者の機体では、上流の設定のままだと高さが安定しなかったので、加速度計の範囲と高度の速度ループの設定を変えました ([flying.md](flying.md#xiao-を載せた機体で作者が変えた設定))。XIAO を載せた機体の質量、重心、慣性は測っていません。
