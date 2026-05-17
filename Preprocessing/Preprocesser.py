import pandas as pd
import os
from sklearn.preprocessing import MinMaxScaler

if os.path.isfile('Full Dataset.csv'):
    os.remove('Full Dataset.csv')
scaler = MinMaxScaler()

files = os.listdir()
csv_files = [file for file in files if 'csv' in file]

dfs = [pd.read_csv(file) for file in csv_files]
big_boy_df=dfs[0]
geoloc=dfs[1]
dfs=dfs[2:]
geoloc = geoloc.groupby('geolocation_zip_code_prefix', as_index=False).agg({
    'geolocation_lat': 'mean',
    'geolocation_lng': 'mean',
    'geolocation_city': lambda x: x.mode().iloc[0],
    'geolocation_state': lambda x: x.mode().iloc[0]
})



for df in dfs:
    common_col = big_boy_df.columns.intersection(df.columns)
    big_boy_df=pd.merge(big_boy_df,df,on=common_col[0],how='inner')

big_boy_df=pd.merge(big_boy_df,geoloc.add_suffix('_customer'),left_on='customer_zip_code_prefix',right_on='geolocation_zip_code_prefix_customer',how='left')

big_boy_df=pd.merge(big_boy_df,geoloc.add_suffix('_seller'),left_on='seller_zip_code_prefix',right_on='geolocation_zip_code_prefix_seller',how='left')


big_boy_df.drop(columns=['review_comment_message','review_comment_title','seller_zip_code_prefix','geolocation_zip_code_prefix_customer','geolocation_zip_code_prefix_seller','customer_id','customer_unique_id','customer_zip_code_prefix','seller_id','order_id','product_id','review_id','customer_city','customer_state','seller_city','seller_state','geolocation_city_customer','geolocation_state_customer','geolocation_city_seller','geolocation_state_seller','product_category_name'],inplace=True) 
# Save the result to a new CSV

big_boy_df[['geolocation_lat_customer']] = scaler.fit_transform(big_boy_df[['geolocation_lat_customer']])
big_boy_df[['geolocation_lng_customer']] = scaler.fit_transform(big_boy_df[['geolocation_lng_customer']])  
big_boy_df[['geolocation_lat_seller']] = scaler.fit_transform(big_boy_df[['geolocation_lat_seller']])
big_boy_df[['geolocation_lng_seller']] = scaler.fit_transform(big_boy_df[['geolocation_lng_seller']])

big_boy_df[['price']] = scaler.fit_transform(big_boy_df[['price']])
big_boy_df[['freight_value']] = scaler.fit_transform(big_boy_df[['freight_value']])  
big_boy_df[['payment_value']] = scaler.fit_transform(big_boy_df[['payment_value']])
big_boy_df[['product_name_lenght']] = scaler.fit_transform(big_boy_df[['product_name_lenght']])

big_boy_df[['product_description_lenght']] = scaler.fit_transform(big_boy_df[['product_description_lenght']])
big_boy_df[['product_weight_g']] = scaler.fit_transform(big_boy_df[['product_weight_g']])  
big_boy_df[['product_length_cm']] = scaler.fit_transform(big_boy_df[['product_length_cm']])
big_boy_df[['product_height_cm']] = scaler.fit_transform(big_boy_df[['product_height_cm']])
big_boy_df[['product_width_cm']] = scaler.fit_transform(big_boy_df[['product_width_cm']])
date_columns = ['order_purchase_timestamp','order_approved_at','order_delivered_carrier_date','order_delivered_customer_date','order_estimated_delivery_date','shipping_limit_date','review_creation_date','review_answer_timestamp']

for i in date_columns:
    big_boy_df[i] = pd.to_datetime(big_boy_df[i])
    big_boy_df[i] = big_boy_df[i].astype('int64') // 10**9

big_boy_df['Lateness']=big_boy_df['order_delivered_customer_date']-big_boy_df['order_estimated_delivery_date']



big_boy_df_cat = pd.get_dummies(big_boy_df, columns=['product_category_name_english'])

big_boy_df.drop(columns=['product_category_name_english'])

big_boy_df.to_csv('Full Dataset ex category.csv', index=False)
big_boy_df_cat.to_csv('Full Dataset inc category.csv', index=False)


print(big_boy_df.shape)
print(big_boy_df.sample())

