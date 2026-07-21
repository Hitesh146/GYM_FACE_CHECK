import streamlit as st
import cv2
import numpy as np
import pandas as pd
import face_recognition
import datetime
import os
import pickle
import qrcode
import io
from PIL import Image

st.set_page_config(page_title="Gym Face Check", page_icon="💪")

# ---------------- Files & folders ----------------
DATA_FILE = "members.pkl"
ATT_FILE = "attendance.pkl"
QR_DIR = "qr_codes"
os.makedirs(QR_DIR, exist_ok=True)

# ---------------- Load members ----------------
if os.path.exists(DATA_FILE):
    with open(DATA_FILE, "rb") as f:
        members = pickle.load(f)

    # compatibility for older pickles
    if "Phone" not in members.columns:
        members["Phone"] = ""

    if "Start_Date" in members.columns:
        members["Start_Date"] = pd.to_datetime(members["Start_Date"], errors="coerce").dt.date
    if "End_Date" in members.columns:
        members["End_Date"] = pd.to_datetime(members["End_Date"], errors="coerce").dt.date
else:
    members = pd.DataFrame(columns=["Name", "Phone", "Encoding", "Start_Date", "End_Date"])

# ---------------- Load attendance ----------------
if os.path.exists(ATT_FILE):
    with open(ATT_FILE, "rb") as f:
        attendance = pickle.load(f)
else:
    attendance = pd.DataFrame(columns=["Name", "Phone", "Date", "Time", "Status", "Confidence"])

# ---------------- Helpers ----------------
def save_data():
    with open(DATA_FILE, "wb") as f:
        pickle.dump(members, f)

def save_att():
    with open(ATT_FILE, "wb") as f:
        pickle.dump(attendance, f)

def encoding_from_face_location(full_image_rgb, face_location):
    encs = face_recognition.face_encodings(full_image_rgb, [face_location])
    return encs[0] if len(encs) > 0 else None

def _to_date(d):
    if d is None:
        return None
    if isinstance(d, datetime.date) and not isinstance(d, pd.Timestamp):
        return d
    if isinstance(d, pd.Timestamp):
        return d.date()
    if isinstance(d, datetime.datetime):
        return d.date()
    try:
        return pd.to_datetime(d).date()
    except Exception:
        return None

def calculate_days_left(end_date):
    end = _to_date(end_date)
    if end is None:
        return 0
    today = datetime.date.today()
    return max(0, (end - today).days)

def safe_filename(name, phone=""):
    s = f"{name}_{phone}".strip().replace(" ", "_")
    return "".join(c for c in s if c.isalnum() or c in ("_", "-")).rstrip("_")

def gen_qr(name, phone, expiry_date):
    text = f"Name: {name}\nPhone: {phone}\nExpiry: {expiry_date}"
    qr = qrcode.QRCode(box_size=6, border=2)
    qr.add_data(text)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    # Ensure a PIL Image
    if not isinstance(img, Image.Image):
        img = Image.fromarray(np.array(img))
    return img

def add_attendance(name, phone, status, confidence):
    global attendance
    now = datetime.datetime.now()
    row = {
        "Name": name,
        "Phone": phone,
        "Date": now.date().isoformat(),
        "Time": now.time().strftime("%H:%M:%S"),
        "Status": status,
        "Confidence": round(confidence * 100, 1)  # percent
    }
    attendance = pd.concat([attendance, pd.DataFrame([row])], ignore_index=True)
    save_att()

# ---------------- Sidebar / Menu ----------------
st.sidebar.title("💪 Gym Face Check")
choice = st.sidebar.radio(
    "Go to:",
    ["Register Member", "Recognize Member", "Manage Members", "Upload Existing Member Photo"]
)

# ---------------- PAGE: REGISTER MEMBER ----------------
if choice == "Register Member":
    st.title("🏋️ Register New Member")

    name = st.text_input("Enter Member Name *")
    phone = st.text_input("Enter Phone Number *")
    months = st.number_input("Membership Duration (Months) *", 1, 12, 1)
    start_date = datetime.date.today()
    end_date = start_date + datetime.timedelta(days=months * 30)

    st.info("📸 Click 'Capture Photo' only when face is visible in camera")

    run_cam = st.checkbox("Start Camera", key="register_cam")
    capture_btn = st.button("Capture Photo", key="register_capture")
    FRAME_WINDOW = st.image([])

    if run_cam:
        cap = cv2.VideoCapture(0)
        captured = False
        validation_error_shown = False

        while run_cam and not captured:
            ret, frame = cap.read()
            if not ret:
                st.error("Failed to open camera.")
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            FRAME_WINDOW.image(rgb_frame)

            if capture_btn:
                # validate
                if not name.strip() or not phone.strip():
                    if not validation_error_shown:
                        st.error("⚠️ Please fill in all required fields (Name, Phone, Membership Duration) before capturing.")
                        validation_error_shown = True
                    continue

                # flush frames to avoid stale capture
                for _ in range(5):
                    cap.read()

                ret2, frame2 = cap.read()
                if not ret2:
                    st.error("Camera read failed. Try again.")
                    continue

                frame2 = cv2.flip(frame2, 1)
                rgb_frame2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2RGB)
                face_locations = face_recognition.face_locations(rgb_frame2)
                if len(face_locations) == 1:
                    enc = encoding_from_face_location(rgb_frame2, face_locations[0])
                    if enc is not None:
                        # check duplicate
                        if len(members) > 0:
                            known_encodings = list(members["Encoding"])
                            known_names = list(members["Name"])
                            distances = face_recognition.face_distance(known_encodings, enc)
                            min_idx = int(np.argmin(distances))
                            if distances[min_idx] < 0.43:
                                st.error(f"⚠️ This face already exists in the system as '{known_names[min_idx]}'. Registration stopped.")
                                st.image(rgb_frame2, caption="Captured Photo (duplicate)", use_column_width=True)
                                captured = True
                                continue

                        # save new member
                        new_row = pd.DataFrame({
                            "Name": [name],
                            "Phone": [phone],
                            "Encoding": [enc],
                            "Start_Date": [start_date],
                            "End_Date": [end_date],
                        })
                        members.loc[len(members)] = new_row.iloc[0]
                        save_data()

                        # generate QR (Name + Phone + Expiry)
                        qr_img = gen_qr(name, phone, end_date.isoformat())
                        fname = safe_filename(name, phone) + ".png"
                        qr_path = os.path.join(QR_DIR, fname)
                        qr_img.save(qr_path)

                        st.image(rgb_frame2, caption=f"📸 Registered Photo for {name}", use_column_width=True)
                        st.success(f"✅ {name} registered successfully!")
                        st.write(f"📅 Membership valid till **{end_date}**")
                        st.write(f"📞 Phone: {phone}")

                        # show QR by converting PIL to bytes
                        buf = io.BytesIO()
                        qr_img.save(buf, format="PNG")
                        buf.seek(0)
                        st.write("QR Code (saved locally):")
                        st.image(buf.getvalue(), width=180)
                        buf.seek(0)

                        captured = True
                    else:
                        st.warning("⚠️ Could not generate encoding. Try again.")
                elif len(face_locations) == 0:
                    st.warning("No face detected.")
                else:
                    st.warning("Multiple faces detected. Please ensure only one face is visible.")
        cap.release()

# ---------------- PAGE: RECOGNIZE MEMBER ----------------
elif choice == "Recognize Member":
    st.title("📷 Recognize Member")

    run_cam = st.checkbox("Start Camera", key="recognize_cam")
    capture_btn = st.button("Capture Photo", key="recognize_capture")
    FRAME_WINDOW = st.image([])

    if run_cam:
        cap = cv2.VideoCapture(0)
        recognized_name = None

        while run_cam and recognized_name is None:
            ret, frame = cap.read()
            if not ret:
                st.error("Failed to open camera.")
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            FRAME_WINDOW.image(rgb_frame)

            if capture_btn:
                if len(members) == 0:
                    st.warning("No members registered yet.")
                    break

                face_locations = face_recognition.face_locations(rgb_frame)
                encodings = face_recognition.face_encodings(rgb_frame, face_locations)

                if encodings:
                    known_encodings = list(members["Encoding"])
                    known_names = list(members["Name"])

                    for face_encoding in encodings:
                        distances = face_recognition.face_distance(known_encodings, face_encoding)
                        min_idx = int(np.argmin(distances))
                        best_distance = distances[min_idx]
                        THRESHOLD = 0.43  # slightly relaxed to work with uploaded images

                        recognized_name = known_names[min_idx]
                        expiry_raw = members.loc[min_idx, "End_Date"]
                        expiry_date = _to_date(expiry_raw)
                        remaining_days = calculate_days_left(expiry_date)
                        phone = members.loc[min_idx, "Phone"]

                        # Confidence value (1 - distance) clipped to [0,1]
                        confidence = max(0.0, min(1.0, 1 - best_distance))

                        if best_distance < THRESHOLD:
                            st.success(f"✅ Member Recognized: {recognized_name}")
                            st.write(f"📞 Phone: {phone}")
                            st.write(f"📅 Membership Ends: **{expiry_date}**")
                            st.write(f"⏳ Days Remaining: **{remaining_days} days**")
                            st.write(f"🎯 Match Confidence: {confidence * 100:.1f}%")

                            # colored status + expiry alerts
                            if remaining_days <= 0:
                                st.markdown("<span style='color:red; font-weight:bold;'>🔴 Expired Membership</span>", unsafe_allow_html=True)
                                status = "Expired"
                            elif remaining_days <= 3:
                                st.markdown("<span style='color:orange; font-weight:bold;'>🟠 Expires Soon</span>", unsafe_allow_html=True)
                                status = "ExpiresSoon"
                            else:
                                st.markdown("<span style='color:green; font-weight:bold;'>🟢 Active Membership</span>", unsafe_allow_html=True)
                                status = "Active"

                            # Save attendance (confident matches)
                            add_attendance(recognized_name, phone, status, confidence)
                        elif best_distance < 0.47:
                            # low-confidence match but still show info and log
                            st.warning(f"⚠️ Low-confidence match for {recognized_name}")
                            st.write(f"📞 Phone: {phone}")
                            st.write(f"📅 Membership Ends: **{expiry_date}**")
                            st.write(f"🎯 Match Confidence: {confidence * 100:.1f}%")
                            if remaining_days <= 0:
                                st.markdown("<span style='color:red; font-weight:bold;'>🔴 Expired Membership</span>", unsafe_allow_html=True)
                                status = "Expired"
                            elif remaining_days <= 3:
                                st.markdown("<span style='color:orange; font-weight:bold;'>🟠 Expires Soon</span>", unsafe_allow_html=True)
                                status = "ExpiresSoon"
                            else:
                                st.markdown("<span style='color:orange; font-weight:bold;'>🟠 Active (uncertain)</span>", unsafe_allow_html=True)
                                status = "ActiveUncertain"

                            add_attendance(recognized_name, phone, status, confidence)
                        else:
                            st.warning("❌ No Match Found.")
                else:
                    st.warning("No face detected.")
        cap.release()

# ---------------- PAGE: MANAGE MEMBERS ----------------
elif choice == "Manage Members":
    st.title("🗂️ Manage Registered Members")

    if len(members) > 0:
        search_query = st.text_input("🔍 Search by Name or Phone")
        df_show = members.copy()
        df_show["End_Date"] = df_show["End_Date"].apply(_to_date)
        df_show["Start_Date"] = df_show["Start_Date"].apply(_to_date)
        df_show["Days_Left"] = df_show["End_Date"].apply(calculate_days_left)

        if search_query.strip():
            df_show = df_show[df_show["Name"].str.contains(search_query, case=False, na=False) |
                              df_show["Phone"].astype(str).str.contains(search_query, case=False, na=False)]

        st.dataframe(df_show[["Name", "Phone", "Start_Date", "End_Date", "Days_Left"]])

        # delete member
        delete_name = st.selectbox("Select Member to Delete", [""] + list(members["Name"]))
        if delete_name and st.button("Delete Member", key="delete_member"):
            # also remove QR file if exists
            idx_del = members[members["Name"] == delete_name].index
            if len(idx_del) > 0:
                idx_del = idx_del[0]
                phone_del = members.loc[idx_del, "Phone"]
                fname = safe_filename(delete_name, phone_del) + ".png"
                qr_path = os.path.join(QR_DIR, fname)
                if os.path.exists(qr_path):
                    try:
                        os.remove(qr_path)
                    except Exception:
                        pass
            members.drop(members[members["Name"] == delete_name].index, inplace=True)
            members.reset_index(drop=True, inplace=True)
            save_data()
            st.success(f"{delete_name} deleted successfully!")

        st.markdown("---")

        # Renewal
        st.subheader("🔁 Renew Membership")
        renew_name = st.selectbox("Select Member to Renew", [""] + list(members["Name"]), key="renew_member")
        if renew_name:
            add_months = st.selectbox("Add Months", [1, 3, 6, 12], key="add_months_select")
            if st.button("Renew Now", key=f"renew_now_{renew_name}"):
                idx = members[members["Name"] == renew_name].index[0]
                old_end_date = _to_date(members.loc[idx, "End_Date"]) or datetime.date.today()
                new_end_date = old_end_date + datetime.timedelta(days=int(add_months) * 30)
                members.loc[idx, "End_Date"] = new_end_date
                save_data()
                st.success(f"✅ {renew_name}'s membership renewed till {new_end_date}")

        st.markdown("---")

        # QR preview + download
        st.subheader("🧾 QR Code for Member")
        qr_member = st.selectbox("Select Member to View QR", [""] + list(members["Name"]), key="qr_member_select")

        if qr_member:
            fname = safe_filename(qr_member, members.loc[members["Name"] == qr_member, "Phone"].values[0]) + ".png"
            qr_path = os.path.join(QR_DIR, fname)

            if os.path.exists(qr_path):
                # load image and send bytes to st.image and download
                pil_img = Image.open(qr_path)
                buf = io.BytesIO()
                pil_img.save(buf, format="PNG")
                buf.seek(0)

                st.image(buf.getvalue(), caption=f"QR Code for {qr_member}", width=200)

                st.download_button(
                    label="⬇ Download QR Code",
                    data=buf.getvalue(),
                    file_name=f"{qr_member}_QR.png",
                    mime="image/png",
                    key=f"download_qr_{qr_member}"
                )
            else:
                st.error("⚠ QR Code not found for this member.")

        st.markdown("---")

        # Downloads - Members CSV
        st.subheader("Export Data")
        mem_csv = df_show[["Name", "Phone", "Start_Date", "End_Date", "Days_Left"]].copy()
        mem_csv["Start_Date"] = mem_csv["Start_Date"].astype(str)
        mem_csv["End_Date"] = mem_csv["End_Date"].astype(str)
        csv_members = mem_csv.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download Members CSV", data=csv_members, file_name="members.csv", mime="text/csv")

        # Attendance table + download
        st.subheader("Attendance Log")
        if len(attendance) > 0:
            st.dataframe(attendance.tail(200))
            att_csv = attendance.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download Attendance CSV", data=att_csv, file_name="attendance.csv", mime="text/csv")
        else:
            st.info("No attendance records yet.")
    else:
        st.info("No members registered yet.")

# ---------------- PAGE: UPLOAD EXISTING MEMBER PHOTO ----------------
elif choice == "Upload Existing Member Photo":
    st.title("📤 Upload Existing Member Photo")

    name = st.text_input("Enter Member Name *")
    phone = st.text_input("Enter Phone Number *")
    start_date = st.date_input("Enter Start Date", datetime.date.today())
    months = st.number_input("Membership Duration (Months) *", 1, 12, 1)
    end_date = start_date + datetime.timedelta(days=months * 30)

    uploaded_file = st.file_uploader("Upload Member Image (jpg/png)", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        if not name.strip() or not phone.strip():
            st.error("⚠️ Please fill all fields (Name, Phone, Membership Duration) before uploading.")
        else:
            img_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            image = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
            rgb_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            st.image(rgb_img, caption="Uploaded Image", use_column_width=True)

            faces = face_recognition.face_locations(rgb_img)
            if len(faces) == 1:
                enc = encoding_from_face_location(rgb_img, faces[0])
                if enc is not None:
                    # avoid duplicates
                    if len(members) > 0:
                        known_encodings = list(members["Encoding"])
                        known_names = list(members["Name"])
                        distances = face_recognition.face_distance(known_encodings, enc)
                        min_idx = int(np.argmin(distances))
                        if distances[min_idx] < 0.43:
                            st.error(f"⚠️ This face already exists in the system as '{known_names[min_idx]}'. Upload stopped.")
                        else:
                            new_row = pd.DataFrame({
                                "Name": [name],
                                "Phone": [phone],
                                "Encoding": [enc],
                                "Start_Date": [start_date],
                                "End_Date": [end_date],
                            })
                            members.loc[len(members)] = new_row.iloc[0]
                            save_data()
                            # generate QR
                            qr_img = gen_qr(name, phone, end_date.isoformat())
                            fname = safe_filename(name, phone) + ".png"
                            qr_img.save(os.path.join(QR_DIR, fname))

                            st.success(f"✅ {name} added successfully from uploaded photo!")
                            st.write(f"📅 Membership valid till **{end_date}**")
                            st.write(f"📞 Phone: {phone}")
                            buf = io.BytesIO()
                            qr_img.save(buf, format="PNG")
                            buf.seek(0)
                            st.image(buf.getvalue(), width=180)
                    else:
                        new_row = pd.DataFrame({
                            "Name": [name],
                            "Phone": [phone],
                            "Encoding": [enc],
                            "Start_Date": [start_date],
                            "End_Date": [end_date],
                        })
                        members.loc[len(members)] = new_row.iloc[0]
                        save_data()
                        # generate QR
                        qr_img = gen_qr(name, phone, end_date.isoformat())
                        fname = safe_filename(name, phone) + ".png"
                        qr_img.save(os.path.join(QR_DIR, fname))

                        st.success(f"✅ {name} added successfully from uploaded photo!")
                        st.write(f"📅 Membership valid till **{end_date}**")
                        st.write(f"📞 Phone: {phone}")
                        buf = io.BytesIO()
                        qr_img.save(buf, format="PNG")
                        buf.seek(0)
                        st.image(buf.getvalue(), width=180)
                else:
                    st.warning("⚠️ Could not encode face. Try another image.")
            elif len(faces) == 0:
                st.warning("❌ No face detected.")
            else:
                st.warning("⚠️ Multiple faces detected. Upload one person only.")

# ---------------- Footer ----------------
st.markdown("<hr><center>Made with ❤️ for Gym Face Check System</center>", unsafe_allow_html=True)
